# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "pymatgen",
#                "torch", "scikit-learn"]
# ///
"""Prever as propriedades fisicas a partir da estrutura (CGCNN), nao Tc.

Alvo primario = perfil fisico: lambda, omega_log, DOS_EF, debye_T, phonon_freq.
O canonical tem 22.763 lambda, 32.274 omega_log, 39.828 DOS_EF, 15.966 debye_T
e 24.122 phonon_freq com CIF -- muito mais que os 161 Tc com CIF.

Protocolo: 5-fold CV (KFold shuffle seed 42), CGCNN multi-tarefa com NLL
gaussiana heteroscedastica mascarada por tarefa, early stopping em validacao
interna (20% do treino do fold), MAE por propriedade contra o baseline de
prever a media do treino do fold. Grafo do CIF (cutoff 8 A, grau max 12).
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
log = logging.getLogger("phys_props")

N_ELEM = 119
N_RBF = 41
CUTOFF = 8.0
MAX_DEG = 12
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq"]
REPO = "Lumazini-Code/delta-supercon"
REPO_OUT = "Lumazini-Code/delta-supercon-phys-props"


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

    def forward(self, z, src, dst, eattr, batch, deg_node, deg_struct):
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
        h = F.softplus(self.fc1(pooled))
        return torch.stack([head(h) for head in self.heads], dim=1)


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


def load_rows(fs, limit=0):
    files = sorted(fs.glob("datasets/" + REPO + "/canonical/**/*.parquet"))
    log.info("shards=%d", len(files))
    frames = []
    for f in files:
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=["structure_cif", "has_cif"] + PROPS)
        d = t.to_pandas()
        d = d[d["has_cif"]]
        d = d[d[PROPS].notna().any(axis=1)]
        frames.append(d)
        if limit and sum(len(x) for x in frames) >= limit:
            break
    df = pd.concat(frames, ignore_index=True)
    if limit:
        df = df.iloc[:limit].reset_index(drop=True)
    log.info("linhas com CIF e >=1 propriedade fisica: %d", len(df))
    for p in PROPS:
        log.info("  %-12s %d", p, int(df[p].notna().sum()))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--out", default="/tmp/phys_props.pt")
    ap.add_argument("--stats", default="/tmp/phys_props.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s", dev, torch.__version__)

    fs = HfFileSystem()
    df = load_rows(fs, args.limit)
    cifs = df["structure_cif"].tolist()
    log.info("construindo grafos de %d estruturas...", len(cifs))
    gs = build_graphs(cifs, args.workers)
    n_bad = sum(1 for g in gs if g is None)
    log.info("grafos=%d (sem grafo=%d) em %.0fs", len(gs), n_bad,
             time.monotonic() - t0)

    Y = df[PROPS].to_numpy(dtype=np.float64)
    M = np.isfinite(Y).astype(np.float32)

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    cv_mae = {p: [] for p in PROPS}
    cv_base = {p: [] for p in PROPS}
    hist = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(df)):
        log.info("=== fold %d/%d tr=%d te=%d", fold, args.folds,
                 len(tr_idx), len(te_idx))
        rng = np.random.default_rng(42 + fold)
        perm = rng.permutation(len(tr_idx))
        n_val = max(16, int(round(0.2 * len(tr_idx))))
        val_local = perm[:n_val]
        tr_local = perm[n_val:]

        # z-score por tarefa no treino local (so finitos)
        mu = np.zeros(len(PROPS)); sd = np.ones(len(PROPS))
        for j in range(len(PROPS)):
            v = Y[tr_idx[tr_local], j]
            v = v[np.isfinite(v)]
            if len(v):
                mu[j] = v.mean(); sd[j] = v.std() + 1e-6
        Yn = (Y - mu) / sd
        Yn = np.where(np.isfinite(Yn), Yn, 0.0).astype(np.float32)

        model = CGC(n_tasks=len(PROPS)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best = {"score": float("inf"), "epoch": -1}
        best_state = None
        pat = 0

        def predict(idx):
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(idx), args.batch):
                    b = idx[i:i + args.batch]
                    z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                    p = model(z, s, d, dd, bb, deg, dgs)[:, :, 0].cpu().numpy()
                    out.append(p)
            return np.concatenate(out)

        for ep in range(args.epochs):
            ep0 = time.monotonic()
            model.train()
            order = rng.permutation(len(tr_local))
            tot, nb = 0.0, 0
            for i in range(0, len(order), args.batch):
                b = [int(tr_idx[tr_local[j]]) for j in order[i:i + args.batch]]
                z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                pred = model(z, s, d, dd, bb, deg, dgs)
                tgt = torch.from_numpy(Yn[b]).to(dev)
                msk = torch.from_numpy(M[b]).to(dev)
                loss = hetero_nll(pred, tgt, msk)
                if not torch.isfinite(loss):
                    log.error("loss nao finita ep=%d step=%d", ep, i // args.batch)
                    return
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1

            # validacao interna
            vi = [int(tr_idx[j]) for j in val_local]
            pv = predict(vi)
            maes = []
            for j in range(len(PROPS)):
                mj = M[vi, j] > 0
                if mj.sum() == 0:
                    continue
                maes.append(float(np.abs(pv[mj, j] - Yn[vi, j][mj]).mean()))
            score = float(np.mean(maes)) if maes else float("inf")
            log.info("fold=%d ep=%d loss=%.4f val_score=%.4f (%.0fs)",
                     fold, ep, tot / max(nb, 1), score, time.monotonic() - ep0)
            hist.append({"fold": fold, "epoch": ep, "loss": tot / max(nb, 1),
                         "val_score": score})
            if score < best["score"] - 1e-3:
                best = {"score": score, "epoch": ep}
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= args.patience:
                    log.info("early stop fold=%d ep=%d melhor=%d", fold, ep,
                             best["epoch"])
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        pv = predict([int(j) for j in te_idx])
        for j, p in enumerate(PROPS):
            mj = M[te_idx, j] > 0
            if mj.sum() == 0:
                continue
            mae = float(np.abs(pv[mj, j] - Yn[te_idx, j][mj]).mean()) * sd[j]
            base = float(np.abs(Y[te_idx, j][mj]
                                - Y[tr_idx[tr_local], j][np.isfinite(
                                    Y[tr_idx[tr_local], j])].mean()).mean())
            cv_mae[p].append(mae); cv_base[p].append(base)
            log.info("fold=%d %-12s TESTE mae=%.4f base=%.4f (%.0f%%)",
                     fold, p, mae, base, 100 * mae / max(base, 1e-9))

    summary = {}
    for p in PROPS:
        if cv_mae[p]:
            m = float(np.mean(cv_mae[p])); b = float(np.mean(cv_base[p]))
            summary[p] = {"mae": m, "base": b, "ratio": m / max(b, 1e-9),
                          "n": int(M[:, PROPS.index(p)].sum())}
            log.info("=== %-12s MAE=%.4f base=%.4f (%.0f%% do baseline) n=%d",
                     p, m, b, 100 * m / max(b, 1e-9), summary[p]["n"])

    out = {"summary": summary, "history": hist, "n_rows": int(len(df)),
           "folds": args.folds}
    with open(args.stats, "w") as fh:
        json.dump(out, fh, indent=1)
    torch.save({"state": model.state_dict()}, args.out)
    if args.no_upload:
        log.info("--no-upload: nada enviado")
        return
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=REPO_OUT, repo_type="dataset", exist_ok=True)
    api.upload_file(path_or_fileobj=args.stats, path_in_repo="phys_props.json",
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="stats propriedades fisicas")
    api.upload_file(path_or_fileobj=args.out, path_in_repo="phys_props.pt",
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="modelo propriedades fisicas")
    log.info("enviado ao Hub em %.0fs", time.monotonic() - t0)


if __name__ == "__main__":
    main()
