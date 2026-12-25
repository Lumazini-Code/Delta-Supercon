# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "pymatgen",
#                "torch", "scikit-learn"]
# ///
"""Dois testes com o encoder pre-treinado nas 5 propriedades fisicas.

(A) as 5 cabecas (lambda, omega_log, DOS_EF, debye_T, phonon_freq) como
    pre-treino do encoder -> fine-tune da cabeca de Tc nos 161;
(B) o perfil fisico como saida final: prever lambda e omega_log da estrutura
    e passar por Allen-Dynes -> Tc.

Sem vazamento: o pre-treino EXCLUI os 161 supercondutores do distilled (eles
tem lambda/omega_log e estao no canonical). Assim o teste B e out-of-sample e o
teste A usa um encoder que nunca viu aquelas estruturas.

Protocolo de A: 5-fold CV nos 161 (KFold shuffle seed 42), MAE em log(Tc),
early stopping em validacao interna (20% do treino do fold), baseline = media
do treino do fold. Compara com o encoder de 4 tarefas DFT (0.9943) e do zero
(0.9822) ja medidos.
"""
import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem, HfApi

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("phys_encoder")

N_ELEM = 119
N_RBF = 41
CUTOFF = 8.0
MAX_DEG = 12
PHYS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq"]
REPO_CAN = "Lumazini-Code/delta-supercon"
REPO_D = "Lumazini-Code/Delta-Supercon-distilled"
REPO_OUT = "Lumazini-Code/delta-supercon-phys-encoder"


class CGC(nn.Module):
    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_tasks=5):
        super().__init__()
        self.embed = nn.Linear(N_ELEM, atom_fea_len)
        self.convs = nn.ModuleList([
            nn.Linear(2 * atom_fea_len + N_RBF, atom_fea_len)
            for _ in range(n_conv)])
        self.fc1 = nn.Linear(atom_fea_len, h_fea_len)
        self.heads = nn.ModuleList([nn.Linear(h_fea_len, 2)
                                    for _ in range(n_tasks)])
        self.tc_head = nn.Linear(h_fea_len, 2)

    def reps(self, z, src, dst, eattr, batch, deg_node, deg_struct):
        oh = torch.zeros(len(z), N_ELEM, device=z.device)
        oh[torch.arange(len(z)), z.long()] = 1.0
        atom_fea = self.embed(oh)
        for conv in self.convs:
            nei = atom_fea[dst]
            zz = torch.cat([atom_fea[src], nei, eattr], dim=1)
            zz = F.softplus(conv(zz))
            gate = torch.sigmoid(zz) * zz
            new = atom_fea.clone()
            new.index_add_(0, src, gate)
            atom_fea = F.softplus(new / deg_node.unsqueeze(1).clamp_min(1.0))
        pooled = torch.zeros(len(deg_struct), atom_fea.shape[1],
                             device=atom_fea.device)
        pooled.index_add_(0, batch, atom_fea)
        pooled = pooled / deg_struct.unsqueeze(1).clamp_min(1.0)
        return F.softplus(self.fc1(pooled))

    def forward(self, z, src, dst, eattr, batch, deg_node, deg_struct):
        h = self.reps(z, src, dst, eattr, batch, deg_node, deg_struct)
        return torch.stack([head(h) for head in self.heads], dim=1), \
            self.tc_head(h)


def rbf(dist):
    centers = torch.linspace(0.0, CUTOFF, N_RBF)
    gamma = 1.0 / (centers[1] - centers[0])
    d = dist[:, None] - centers[None, :]
    return torch.exp(-gamma * d ** 2)


def _one(cif):
    from pymatgen.io.cif import CifParser
    try:
        s = CifParser.from_str(cif).parse_structures(primitive=False)[0]
    except Exception:
        return None
    pos = np.array(s.cart_coords, dtype=np.float64)
    cell = np.array(s.lattice.matrix, dtype=np.float64)
    nums = np.array([site.species.elements[0].Z for site in s], dtype=np.int16)
    n = len(pos)
    if n == 0:
        return None
    shifts = np.array([cell[0] * a + cell[1] * b + cell[2] * c
                       for a in (-1, 0, 1) for b in (-1, 0, 1)
                       for c in (-1, 0, 1)])
    all_pos = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    src, dst, dist = [], [], []
    for j in range(n):
        d = all_pos - pos[j]
        r = np.linalg.norm(d, axis=1)
        cand = np.where((r > 1e-6) & (r < CUTOFF))[0]
        if cand.size == 0:
            continue
        order = np.argsort(r[cand])[:MAX_DEG]
        sel = cand[order]
        src.append(np.full(sel.size, j, dtype=np.int32))
        dst.append((sel % n).astype(np.int32))
        dist.append(r[sel].astype(np.float32))
    if not src:
        return None
    return (nums, np.concatenate(src), np.concatenate(dst),
            np.concatenate(dist))


def _chunk(cifs):
    return [_one(c) for c in cifs]


def build_graphs(cifs, workers=8):
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_chunk, [cifs[i:i + 200]
                                    for i in range(0, len(cifs), 200)]):
            out.extend(part)
    return out


def collate(gs, idx, dev):
    zs, ss, ds, dss, bs, degs = [], [], [], [], [], []
    noff = 0
    for k, i in enumerate(idx):
        g = gs[i]
        if g is None:
            g = (np.array([1], dtype=np.int16), np.zeros(0, dtype=np.int32),
                 np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32))
        z, s, d, dd = g
        n = len(z)
        zs.append(torch.from_numpy(z.astype(np.int64)))
        ss.append(torch.from_numpy(s.astype(np.int64)) + noff)
        ds.append(torch.from_numpy(d.astype(np.int64)) + noff)
        dss.append(torch.from_numpy(dd.astype(np.float32)))
        bs.append(torch.full((n,), k, dtype=torch.long))
        degs.append(float(n))
        noff += n
    z = torch.cat(zs); src = torch.cat(ss); dst = torch.cat(ds)
    dist = torch.cat(dss); batch = torch.cat(bs)
    deg = torch.zeros(noff)
    if len(src):
        deg.index_add_(0, src, torch.ones(len(src)))
    deg_struct = torch.tensor(degs, dtype=torch.float32)
    return (z.to(dev), src.to(dev), dst.to(dev), rbf(dist).to(dev),
            batch.to(dev), deg.to(dev), deg_struct.to(dev))


def hetero_nll(pred, tgt, msk):
    mu = pred[:, :, 0]
    ls = pred[:, :, 1].clamp(-6.0, 3.0)
    sig = torch.exp(ls).clamp_min(1e-3)
    tgt = torch.where(torch.isfinite(tgt), tgt, torch.zeros_like(tgt))
    nll = (tgt - mu) ** 2 / (2 * sig ** 2) + ls
    return (nll * msk).sum() / msk.sum().clamp_min(1.0)


def ad_tc(lam, wlog_K, mu=0.1):
    """Allen-Dynes (McMillan), mu*=0.1, f1=f2=1."""
    lam = np.clip(lam, mu + 0.05, None)
    den = lam - mu * (1 + 0.62 * lam)
    return (wlog_K / 1.2) * np.exp(-1.04 * (1 + lam) / den)


def load_phys(fs):
    files = sorted(fs.glob("datasets/" + REPO_CAN + "/canonical/**/*.parquet"))
    log.info("shards=%d", len(files))
    frames = []
    for f in files:
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=["structure_cif", "has_cif"] + PHYS)
        d = t.to_pandas()
        d = d[d["has_cif"]]
        d = d[d[PHYS].notna().any(axis=1)]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    log.info("phys rows=%d", len(df))
    return df


def load_sc(fs):
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + REPO_D + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=[
                "formula_reduced", "structure_cif", "label_state", "Tc_K",
                "lambda", "omega_log"]).to_pandas())
    df = pd.concat(fr, ignore_index=True)
    sc = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)]
    return sc.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-epochs", type=int, default=12)
    ap.add_argument("--pre-patience", type=int, default=4)
    ap.add_argument("--ft-epochs", type=int, default=60)
    ap.add_argument("--ft-patience", type=int, default=12)
    ap.add_argument("--head-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--out", default="/tmp/phys_encoder.pt")
    ap.add_argument("--stats", default="/tmp/phys_encoder.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s", dev, torch.__version__)

    fs = HfFileSystem()
    phys = load_phys(fs)
    sc = load_sc(fs)
    log.info("sc=%d", len(sc))

    # exclui os 161 do pre-treino (sem vazamento)
    sc_cifs = set(sc["structure_cif"].tolist())
    before = len(phys)
    phys = phys[~phys["structure_cif"].isin(sc_cifs)].reset_index(drop=True)
    if args.limit:
        phys = phys.iloc[:args.limit].reset_index(drop=True)
    log.info("pre-treino: %d -> %d (excluidos %d sc)", before, len(phys),
             before - len(phys))

    cifs = phys["structure_cif"].tolist() + sc["structure_cif"].tolist()
    log.info("construindo grafos de %d estruturas...", len(cifs))
    gs = build_graphs(cifs, args.workers)
    n_phys = len(phys)
    log.info("grafos=%d em %.0fs", len(gs), time.monotonic() - t0)

    Y = phys[PHYS].to_numpy(dtype=np.float64)
    M = np.isfinite(Y).astype(np.float32)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n_phys)
    n_val = int(0.1 * n_phys)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    mu = np.zeros(len(PHYS)); sd = np.ones(len(PHYS))
    for j in range(len(PHYS)):
        v = Y[tr_idx, j]; v = v[np.isfinite(v)]
        if len(v):
            mu[j] = v.mean(); sd[j] = v.std() + 1e-6
    Yn = np.where(np.isfinite((Y - mu) / sd), (Y - mu) / sd, 0.0).astype(np.float32)
    log.info("mu=%s sd=%s", np.round(mu, 3).tolist(), np.round(sd, 3).tolist())

    # ---------------- pre-treino 5 cabecas
    model = CGC(n_tasks=len(PHYS)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = {"score": float("inf"), "epoch": -1}
    best_state = None
    pat = 0
    hist_pre = []

    def predict_phys(idx):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), args.batch):
                b = idx[i:i + args.batch]
                z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                p = model(z, s, d, dd, bb, deg, dgs)[0][:, :, 0].cpu().numpy()
                out.append(p)
        return np.concatenate(out)

    for ep in range(args.pre_epochs):
        ep0 = time.monotonic()
        model.train()
        order = rng.permutation(len(tr_idx))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch):
            b = [int(tr_idx[j]) for j in order[i:i + args.batch]]
            z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
            pred, _ = model(z, s, d, dd, bb, deg, dgs)
            loss = hetero_nll(pred, torch.from_numpy(Yn[b]).to(dev),
                              torch.from_numpy(M[b]).to(dev))
            if not torch.isfinite(loss):
                log.error("loss nao finita ep=%d step=%d", ep, i // args.batch)
                return
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        pv = predict_phys([int(j) for j in val_idx])
        maes = []
        for j in range(len(PHYS)):
            mj = M[val_idx, j] > 0
            if mj.sum():
                maes.append(float(np.abs(pv[mj, j] - Yn[val_idx, j][mj]).mean()))
        score = float(np.mean(maes))
        log.info("pre ep=%d loss=%.4f val_score=%.4f (%.0fs)", ep,
                 tot / max(nb, 1), score, time.monotonic() - ep0)
        hist_pre.append({"epoch": ep, "loss": tot / max(nb, 1), "val": score})
        if score < best["score"] - 1e-3:
            best = {"score": score, "epoch": ep}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= args.pre_patience:
                log.info("early stop pre ep=%d melhor=%d", ep, best["epoch"])
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    log.info("pre-treino: melhor ep=%d score=%.4f", best["epoch"], best["score"])

    # ---------------- teste B: perfil fisico como saida final
    sc_idx = list(range(n_phys, n_phys + len(sc)))
    pv = predict_phys(sc_idx)  # (161, 5) normalizado
    lam_p = pv[:, 0] * sd[0] + mu[0]
    wlog_p = pv[:, 1] * sd[1] + mu[1]
    tc_true = sc["Tc_K"].to_numpy(dtype=np.float64)
    lt = np.log(tc_true)
    base_b = float(np.abs(lt - lt.mean()).mean())
    res_b = {"n": int(len(sc)), "base": base_b}
    for name, wl in (("omega_log como K", wlog_p),
                     ("omega_log como cm^-1", wlog_p * 1.4388)):
        pred_tc = ad_tc(lam_p, wl)
        ok = np.isfinite(pred_tc) & (pred_tc > 0)
        mae = float(np.abs(np.log(pred_tc[ok]) - lt[ok]).mean())
        corr = float(np.corrcoef(np.log(pred_tc[ok]), lt[ok])[0, 1])
        res_b[name] = {"mae": mae, "corr": corr, "n": int(ok.sum())}
        log.info("B %s: MAE=%.4f base=%.4f corr=%.3f n=%d", name, mae, base_b,
                 corr, int(ok.sum()))
    # tambem: lambda e omega_log previstos vs reais
    lam_true = sc["lambda"].to_numpy(dtype=np.float64)
    wl_true = sc["omega_log"].to_numpy(dtype=np.float64)
    res_b["lambda_mae"] = float(np.abs(lam_p - lam_true).mean())
    res_b["lambda_base"] = float(np.abs(lam_true - lam_true.mean()).mean())
    res_b["wlog_mae"] = float(np.abs(wlog_p - wl_true).mean())
    res_b["wlog_base"] = float(np.abs(wl_true - wl_true.mean()).mean())
    log.info("B lambda MAE=%.4f base=%.4f | omega_log MAE=%.1f base=%.1f",
             res_b["lambda_mae"], res_b["lambda_base"], res_b["wlog_mae"],
             res_b["wlog_base"])

    # ---------------- teste A: fine-tune de Tc com o encoder pre-treinado
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    y_all = lt.astype(np.float32)
    cv_mae, cv_base, folds_info = [], [], []
    hist_ft = []

    for fold, (tr_i, te_i) in enumerate(kf.split(sc)):
        rngf = np.random.default_rng(42 + fold)
        pm = rngf.permutation(len(tr_i))
        nv = max(8, int(round(0.2 * len(tr_i))))
        val_local = pm[:nv]; tr_local = pm[nv:]
        y_tr = y_all[tr_i]; y_te = y_all[te_i]
        mu_t = float(y_tr[tr_local].mean()); sd_t = float(y_tr[tr_local].std() + 1e-6)
        ytr_n = (y_tr - mu_t) / sd_t; yte_n = (y_te - mu_t) / sd_t

        m = CGC(n_tasks=len(PHYS)).to(dev)
        m.load_state_dict(model.state_dict(), strict=False)
        with torch.no_grad():
            m.tc_head.weight.zero_(); m.tc_head.bias.zero_()
        for n_, p_ in m.named_parameters():
            p_.requires_grad = n_.startswith("tc_head")
        optf = torch.optim.Adam(list(m.tc_head.parameters()), lr=3e-3)
        bestf = {"mae": float("inf"), "epoch": -1}
        bestf_state = None
        patf = 0

        def predict_tc(idx):
            m.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), args.batch):
                    b = idx[i:i + args.batch]
                    z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                    _, ptc = m(z, s, d, dd, bb, deg, dgs)
                    out.append(ptc[:, 0].cpu().numpy())
            return np.concatenate(out)

        for ep in range(args.ft_epochs):
            if ep == args.head_epochs:
                for n_, p_ in m.named_parameters():
                    p_.requires_grad = True
                optf = torch.optim.Adam([
                    {"params": [p for n_, p in m.named_parameters()
                                if not n_.startswith(("tc_head", "heads"))],
                     "lr": args.lr_ft},
                    {"params": list(m.tc_head.parameters()), "lr": 3e-3},
                    {"params": list(m.heads.parameters()), "lr": args.lr_ft},
                ])
            m.train()
            order = rngf.permutation(len(tr_local))
            tot, nb = 0.0, 0
            for i in range(0, len(order), args.batch):
                b = [int(n_phys + tr_i[tr_local[j]]) for j in order[i:i + args.batch]]
                z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                pred4, ptc = m(z, s, d, dd, bb, deg, dgs)
                tgt = torch.tensor(ytr_n[[tr_local[j] for j in order[i:i + args.batch]]],
                                   dtype=torch.float32, device=dev)
                mu_p = ptc[:, 0]; ls = ptc[:, 1].clamp(-6.0, 3.0)
                sig = torch.exp(ls).clamp_min(1e-3)
                loss = ((tgt - mu_p) ** 2 / (2 * sig ** 2) + ls).mean()
                if not torch.isfinite(loss):
                    log.error("loss ft nao finita fold=%d ep=%d", fold, ep)
                    return
                optf.zero_grad(); loss.backward(); optf.step()
                tot += float(loss); nb += 1
            pv_v = predict_tc([int(n_phys + tr_i[j]) for j in val_local])
            mae_v = float(np.abs(pv_v - ytr_n[val_local]).mean()) * sd_t
            hist_ft.append({"fold": fold, "epoch": ep, "loss": tot / max(nb, 1),
                            "val": mae_v})
            if mae_v < bestf["mae"] - 1e-3:
                bestf = {"mae": mae_v, "epoch": ep}
                bestf_state = {k: v.detach().cpu().clone()
                               for k, v in m.state_dict().items()}
                patf = 0
            else:
                patf += 1
                if patf >= args.ft_patience:
                    break
        if bestf_state is not None:
            m.load_state_dict(bestf_state)
        pv_te = predict_tc([int(n_phys + j) for j in te_i])
        mae_te = float(np.abs(pv_te - yte_n).mean()) * sd_t
        bmae = float(np.abs(y_te - y_tr[tr_local].mean()).mean())
        cv_mae.append(mae_te); cv_base.append(bmae)
        folds_info.append({"fold": fold, "mae": mae_te, "base": bmae,
                           "epoch": bestf["epoch"]})
        log.info("A fold=%d TESTE mae=%.4f base=%.4f (ep %d)", fold, mae_te,
                 bmae, bestf["epoch"])

    mae_mean = float(np.mean(cv_mae)); base_mean = float(np.mean(cv_base))
    diffs = np.array(cv_mae) - np.array(cv_base)
    rngb = np.random.default_rng(42)
    boots = [float(rngb.choice(diffs, size=len(diffs), replace=True).mean())
             for _ in range(10000)]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    log.info("A CV %d-fold MAE=%.4f +- %.4f base=%.4f IC95=[%.4f, %.4f]",
             args.folds, mae_mean, float(np.std(cv_mae)), base_mean, lo, hi)

    out = {"A": {"cv_mae": cv_mae, "cv_base": cv_base, "mae_mean": mae_mean,
                 "base_mean": base_mean, "boot_lo": lo, "boot_hi": hi,
                 "folds": folds_info},
           "B": res_b, "pre": {"best": best, "history": hist_pre},
           "ft_history": hist_ft, "n_phys": int(n_phys), "n_sc": int(len(sc)),
           "mu": mu.tolist(), "sd": sd.tolist()}
    with open(args.stats, "w") as fh:
        json.dump(out, fh, indent=1)
    torch.save({"state": model.state_dict()}, args.out)
    if args.no_upload:
        log.info("--no-upload")
        return
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=REPO_OUT, repo_type="dataset", exist_ok=True)
    api.upload_file(path_or_fileobj=args.stats, path_in_repo="phys_encoder.json",
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="stats encoder fisico -> Tc")
    api.upload_file(path_or_fileobj=args.out, path_in_repo="phys_encoder.pt",
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="modelo encoder fisico")
    log.info("enviado ao Hub em %.0fs", time.monotonic() - t0)


if __name__ == "__main__":
    main()
