# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "pandas", "pyarrow", "pymatgen",
#                "scikit-learn", "huggingface_hub"]
# ///
"""Fine-tune da cabeca de Tc sobre o CGCNN pre-treinado (fase 2 do Anexo A).

Carrega os pesos do pretreino de escala (Delta-Supercon-pretrain-graphs:
pretrain_cgcnn_scale.pt, melhor epoca 2, score 0.4838), congela as torres e
treina uma cabeca de Tc em log(Tc). A loss e censurada a esquerda para os
confirmed_non_sc (L por amostra, -log Phi((log L - mu)/sigma)) e os
unidentified ficam fora.

Protocolo (PREREG, Anexo A):
  - avaliacao primaria: MAE em log(Tc) por 5-fold CV nos 161 supercondutores
    do Delta-Supercon-distilled (KFold shuffle, seed 42, igual ao
    learning_curve_cv.py);
  - baseline obrigatorio: o mesmo CGCNN treinado do zero (--from-scratch);
  - criterio: IC 95% do bootstrap pareado (10.000, seed 42) da diferenca de
    MAE excluindo zero e o ganho sobrevivendo ao nulo de permutacao;
  - os confirmed_non_sc (125) entram no treino de todo fold com a loss
    censurada; os unidentified (802) nao entram;
  - nada de Tc/label/missingness na entrada: so o grafo da estrutura.

Estabilidade (PROJECT 5): as torres ficam congeladas e so a cabeca aprende;
--unfreeze descongela as torres depois do aquecimento com lr baixo e mantendo
as 4 losses da fase 1 com peso menor (0.1), para nao esquecer a fisica do
pretreino.

Uso:
  python finetune_tc.py --epochs 40 --unfreeze --head-epochs 10
  python finetune_tc.py --epochs 40 --from-scratch
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem, HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("finetune_tc")

N_ELEM = 119
N_RBF = 41
CUTOFF = 8.0
MAX_DEG = 12
TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom"]
REPO_D = "Lumazini-Code/Delta-Supercon-distilled"
REPO_PRE = "Lumazini-Code/delta-supercon-pretrain-graphs"
REPO_OUT = "Lumazini-Code/delta-supercon-finetune-tc"


# --------------------------------------------------------------- modelo
class CGC(nn.Module):
    """Mesma arquitetura do pretreino: embed -> 3 conv -> fc1 -> cabecas."""

    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_tasks=4):
        super().__init__()
        self.embed = nn.Linear(N_ELEM, atom_fea_len)
        self.convs = nn.ModuleList([
            nn.Linear(2 * atom_fea_len + N_RBF, atom_fea_len)
            for _ in range(n_conv)])
        self.fc1 = nn.Linear(atom_fea_len, h_fea_len)
        self.heads = nn.ModuleList([nn.Linear(h_fea_len, 2)
                                    for _ in range(n_tasks)])
        # cabeca de Tc: mu e log sigma em log(Tc) normalizado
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
            # no isolado (grau 0) existe nos grafos: divide por 0 -> inf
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


# --------------------------------------------------------------- grafos
def _one(cif):
    """CIF -> (z, src, dst, dist) com indices locais, ou None."""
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


def graphs_of(cifs):
    gs = []
    n_bad = 0
    for cif in cifs:
        g = _one(cif)
        if g is None:
            n_bad += 1
            g = (np.array([1], dtype=np.int16), np.zeros(0, dtype=np.int32),
                 np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32))
        gs.append(g)
    if n_bad:
        log.warning("%d CIFs sem grafo (viram no isolado)", n_bad)
    return gs


def collate(gs, idx, dev):
    """Lote de indice de estruturas -> tensores no device."""
    zs, ss, ds, dss, bs, degs = [], [], [], [], [], []
    noff = 0
    for k, i in enumerate(idx):
        z, s, d, dd = gs[i]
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


# --------------------------------------------------------------- losses
def tc_loss(pred, y, L, is_sc):
    """NLL gaussiana em log(Tc) com censura a esquerda.

    pred: (n, 2) -> mu e log sigma em log(Tc) normalizado.
    is_sc: True -> (t - mu)^2/2sig^2 + log sig; False com L>0 -> -log Phi((log L - mu)/sig).
    """
    mu = pred[:, 0]
    ls = pred[:, 1].clamp(-6.0, 3.0)
    sig = torch.exp(ls).clamp_min(1e-3)
    nll_sc = (y - mu) ** 2 / (2 * sig ** 2) + ls
    # L ja vem em log(Tc) normalizado (mesma escala de mu e y)
    z = (L - mu) / sig
    nll_c = -torch.special.log_ndtr(z)
    nll = torch.where(is_sc, nll_sc, nll_c)
    msk = (is_sc | torch.isfinite(L)).float()
    return (nll * msk).sum() / msk.sum().clamp_min(1.0)


def phase1_loss(pred4, y4, m4):
    """As 4 losses NLL heteroscedasticas do pretreino (fase 1), mascaradas."""
    mu = pred4[:, :, 0]
    ls = pred4[:, :, 1].clamp(-6.0, 3.0)
    sig = torch.exp(ls).clamp_min(1e-3)
    tgt = torch.where(torch.isfinite(y4), y4, torch.zeros_like(y4))
    nll = (tgt - mu) ** 2 / (2 * sig ** 2) + ls
    return (nll * m4).sum() / m4.sum().clamp_min(1.0)


# --------------------------------------------------------------- dados
def load_distilled(fs):
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + REPO_D + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=[
                "formula_reduced", "structure_cif", "label_state", "Tc_K",
                "Tc_censoring_L", "split", "family"] + TASKS).to_pandas())
    return pd.concat(fr, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atom-fea", type=int, default=64)
    ap.add_argument("--n-conv", type=int, default=3)
    ap.add_argument("--h-fea", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--head-epochs", type=int, default=10,
                    help="epocas com as torres congeladas antes de descongelar")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--unfreeze", action="store_true")
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--no-censored", action="store_true",
                    help="diagnostico: treina so com os supercondutores")
    ap.add_argument("--perm-null", action="store_true",
                    help="nulo: embaralha log(Tc) dos supercondutores")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--out", default="/tmp/finetune_tc.pt")
    ap.add_argument("--stats", default="/tmp/finetune_tc.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s", dev, torch.__version__)

    fs = HfFileSystem()
    df = load_distilled(fs)
    sc = df[df["label_state"] == "superconductor"].reset_index(drop=True)
    sc = sc[sc["Tc_K"] > 0].reset_index(drop=True)
    nsc = df[df["label_state"] == "confirmed_non_sc"].reset_index(drop=True)
    nsc = nsc[nsc["Tc_censoring_L"] > 0].reset_index(drop=True)
    if args.no_censored:
        nsc = nsc.iloc[0:0]
        log.info("--no-censored: treino so com supercondutores")
    log.info("distilled=%d sc=%d non_sc=%d unidentified=%d", len(df), len(sc),
             len(nsc), int((df["label_state"] == "unidentified").sum()))

    y_all = np.log(sc["Tc_K"].to_numpy(dtype=np.float64)).astype(np.float32)
    if args.perm_null:
        rngp = np.random.default_rng(42)
        y_all = rngp.permutation(y_all)
        log.info("nulo de permutacao: log(Tc) embaralhado")
    log.info("log(Tc) n=%d media=%.3f sd=%.3f", len(y_all),
             float(y_all.mean()), float(y_all.std()))

    state = None
    if not args.from_scratch:
        p = hf_hub_download(REPO_PRE, "pretrain_cgcnn_scale.pt",
                            repo_type="dataset")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state = ck["state"]
        log.info("pesos do pretreino: best=%s mu=%s", ck.get("best"),
                 np.round(ck.get("mu", []), 3).tolist())

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)

    cv_mae, cv_base, folds_info = [], [], []
    hist_all = []
    err_pairs = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(sc)):
        log.info("=== fold %d/%d tr=%d te=%d", fold, args.folds,
                 len(tr_idx), len(te_idx))
        # validacao interna para o early stopping: o fold de teste so e tocado
        # no fim (escolher epoca pelo teste e selecao em dados de teste).
        rngf = np.random.default_rng(42 + fold)
        perm = rngf.permutation(len(tr_idx))
        n_val = max(8, int(round(0.2 * len(tr_idx))))
        val_local = perm[:n_val]
        tr_local = perm[n_val:]
        tr = sc.iloc[tr_idx].reset_index(drop=True)
        te = sc.iloc[te_idx].reset_index(drop=True)
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]
        mu_t, sd_t = float(y_tr[tr_local].mean()), float(y_tr[tr_local].std() + 1e-6)
        ytr_n = (y_tr - mu_t) / sd_t
        yte_n = (y_te - mu_t) / sd_t

        # estruturas: treino = sc do fold + todos os non_sc (loss censurada)
        cifs = tr["structure_cif"].tolist() + nsc["structure_cif"].tolist() \
            + te["structure_cif"].tolist()
        n_tr, n_ns, n_te = len(tr), len(nsc), len(te)
        gs = graphs_of(cifs)
        log.info("fold=%d grafos=%d (%.0fs)", fold, len(gs),
                 time.monotonic() - t0)

        y_t = torch.tensor(ytr_n, dtype=torch.float32, device=dev)
        # L em log(Tc) normalizado: a censura compara log L com mu na mesma escala
        L_raw = nsc["Tc_censoring_L"].to_numpy(dtype=np.float64)
        L_t = torch.tensor((np.log(L_raw) - mu_t) / sd_t,
                           dtype=torch.float32, device=dev)
        # alvos da fase 1 para as 4 tarefas (so para o descongelamento)
        y4 = np.stack([tr[t].to_numpy(dtype=np.float64) for t in TASKS], axis=1)
        m4 = np.isfinite(y4).astype(np.float32)
        y4n = np.zeros_like(y4, dtype=np.float32)
        for j in range(len(TASKS)):
            v = y4[:, j][m4[:, j] > 0]
            if len(v):
                y4n[:, j] = (y4[:, j] - v.mean()) / (v.std() + 1e-6)
        y4n = np.where(np.isfinite(y4n), y4n, 0.0).astype(np.float32)
        y4_all = torch.cat([torch.tensor(y4n, device=dev),
                            torch.zeros(n_ns, len(TASKS), device=dev),
                            torch.zeros(n_te, len(TASKS), device=dev)], 0)
        m4_all = torch.cat([torch.tensor(m4, device=dev),
                            torch.zeros(n_ns, len(TASKS), device=dev),
                            torch.zeros(n_te, len(TASKS), device=dev)], 0)

        model = CGC(atom_fea_len=args.atom_fea, n_conv=args.n_conv,
                    h_fea_len=args.h_fea).to(dev)
        if state is not None:
            # so carrega o que tem a mesma forma: encoder maior nao herda os
            # pesos do pretreino de 64/3/128 (formas diferentes)
            own = model.state_dict()
            compat = {k: v for k, v in state.items()
                      if k in own and own[k].shape == v.shape}
            skipped = [k for k in state if k not in compat]
            model.load_state_dict(compat, strict=False)
            log.info("pesos herdados=%d/%d (ignorados: %s)", len(compat),
                     len(state), skipped[:4])
        with torch.no_grad():
            model.tc_head.weight.zero_()
            model.tc_head.bias.zero_()

        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith("tc_head")
        opt = torch.optim.Adam(list(model.tc_head.parameters()), lr=args.lr)
        best = {"mae": float("inf"), "epoch": -1}
        best_state = None
        pat = 0
        n_train_pool = n_tr + n_ns

        def predict(idx_global):
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(idx_global), args.batch):
                    b = idx_global[i:i + args.batch]
                    z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                    _, ptc = model(z, s, d, dd, bb, deg, dgs)
                    out.append(ptc[:, 0].cpu().numpy())
            return np.concatenate(out)

        for ep in range(args.epochs):
            ep0 = time.monotonic()
            if args.unfreeze and ep == args.head_epochs:
                for n_, p_ in model.named_parameters():
                    p_.requires_grad = True
                opt = torch.optim.Adam([
                    {"params": [p for n_, p in model.named_parameters()
                                if not n_.startswith(("tc_head", "heads"))],
                     "lr": args.lr_ft},
                    {"params": list(model.tc_head.parameters()), "lr": args.lr},
                    {"params": list(model.heads.parameters()), "lr": args.lr_ft},
                ])
                log.info("fold=%d ep=%d descongelado (lr_ft=%.1e)", fold, ep,
                         args.lr_ft)
            model.train()
            # so as estruturas de treino local (sc) + non_sc
            pool = [int(j) for j in tr_local] + list(range(n_tr, n_tr + n_ns))
            order = torch.randperm(len(pool)).tolist()
            tot, nb = 0.0, 0
            for i in range(0, len(pool), args.batch):
                b = [pool[j] for j in order[i:i + args.batch]]
                z, s, d, dd, bb, deg, dgs = collate(gs, b, dev)
                pred4, pred_tc = model(z, s, d, dd, bb, deg, dgs)
                pos = {j: k for k, j in enumerate(b)}
                idx_t = [j for j in b if j < n_tr]
                idx_n = [j for j in b if j >= n_tr]
                preds, ys, Ls, scs = [], [], [], []
                if idx_t:
                    sel = torch.tensor([pos[j] for j in idx_t], device=dev)
                    preds.append(pred_tc[sel])
                    ys.append(y_t[idx_t])
                    Ls.append(torch.zeros(len(idx_t), device=dev))
                    scs.append(torch.ones(len(idx_t), dtype=torch.bool, device=dev))
                if idx_n:
                    sel = torch.tensor([pos[j] for j in idx_n], device=dev)
                    preds.append(pred_tc[sel])
                    ys.append(torch.zeros(len(idx_n), device=dev))
                    Ls.append(L_t[[j - n_tr for j in idx_n]])
                    scs.append(torch.zeros(len(idx_n), dtype=torch.bool, device=dev))
                loss = tc_loss(torch.cat(preds), torch.cat(ys), torch.cat(Ls),
                               torch.cat(scs))
                if args.unfreeze and ep >= args.head_epochs:
                    b4 = torch.tensor(b, device=dev)
                    loss = loss + 0.1 * phase1_loss(pred4, y4_all[b4], m4_all[b4])
                if not torch.isfinite(loss):
                    log.error("loss nao finita ep=%d step=%d", ep, i // args.batch)
                    return
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1

            # validacao INTERNA (early stopping)
            pv = predict([int(j) for j in val_local])
            mae_v = float(np.abs(pv - ytr_n[val_local]).mean()) * sd_t
            base_v = float(np.abs(y_tr[val_local] - y_tr[tr_local].mean()).mean())
            log.info("fold=%d ep=%d loss=%.4f val=%.4f base=%.4f (%.0fs)",
                     fold, ep, tot / max(nb, 1), mae_v, base_v,
                     time.monotonic() - ep0)
            hist_all.append({"fold": fold, "epoch": ep,
                             "loss": tot / max(nb, 1), "val_mae": mae_v,
                             "val_base": base_v})
            if mae_v < best["mae"] - args.min_delta:
                best = {"mae": mae_v, "epoch": ep}
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= args.patience:
                    log.info("early stop fold=%d ep=%d melhor=%d", fold, ep,
                             best["epoch"])
                    break

        # teste: so agora, com os pesos da melhor epoca de validacao interna
        if best_state is not None:
            model.load_state_dict(best_state)
        pv_te = predict(list(range(n_tr + n_ns, n_tr + n_ns + n_te)))
        mae_te = float(np.abs(pv_te - yte_n).mean()) * sd_t
        bmae = float(np.abs(y_te - y_tr[tr_local].mean()).mean())
        cv_mae.append(mae_te); cv_base.append(bmae)
        folds_info.append({"fold": fold, "mae": mae_te, "base": bmae,
                           "val_mae": best["mae"], "epoch": best["epoch"]})
        log.info("fold=%d TESTE mae=%.4f base=%.4f (ep %d, val %.4f)",
                 fold, mae_te, bmae, best["epoch"], best["mae"])

    mae_mean = float(np.mean(cv_mae)); base_mean = float(np.mean(cv_base))
    log.info("=== CV %d-fold MAE=%.4f +- %.4f baseline=%.4f",
             args.folds, mae_mean, float(np.std(cv_mae)), base_mean)

    diffs = np.array(cv_mae) - np.array(cv_base)
    rng = np.random.default_rng(42)
    boots = [float(rng.choice(diffs, size=len(diffs), replace=True).mean())
             for _ in range(10000)]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    log.info("bootstrap IC95 (MAE - base) = [%.4f, %.4f]", lo, hi)

    out = {"cv_mae": cv_mae, "cv_base": cv_base, "mae_mean": mae_mean,
           "base_mean": base_mean, "boot_lo": lo, "boot_hi": hi,
           "from_scratch": bool(args.from_scratch),
           "unfreeze": bool(args.unfreeze),
           "no_censored": bool(args.no_censored),
           "perm_null": bool(args.perm_null),
           "folds": folds_info, "history": hist_all,
           "n_sc": int(len(sc)), "n_non_sc": int(len(nsc)),
           "sd_log_tc": float(y_all.std())}
    with open(args.stats, "w") as fh:
        json.dump(out, fh, indent=1)
    torch.save({"state": model.state_dict()}, args.out)

    if args.no_upload:
        log.info("--no-upload: nada enviado ao Hub")
        return
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=REPO_OUT, repo_type="dataset", exist_ok=True)
    tag = ("_null" if args.perm_null else
           ("_scratch" if args.from_scratch else "_pretrained"))
    tag += "_unfrozen" if args.unfreeze else "_head"
    if args.no_censored:
        tag += "_nocens"
    if (args.atom_fea, args.n_conv, args.h_fea) != (64, 3, 128):
        tag += "_a%d_c%d_h%d" % (args.atom_fea, args.n_conv, args.h_fea)
    api.upload_file(path_or_fileobj=args.stats,
                    path_in_repo="finetune_tc%s.json" % tag,
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="stats fine-tune Tc %s" % tag)
    api.upload_file(path_or_fileobj=args.out,
                    path_in_repo="finetune_tc%s.pt" % tag,
                    repo_id=REPO_OUT, repo_type="dataset",
                    commit_message="modelo fine-tune Tc %s" % tag)
    log.info("enviado ao Hub (%s) em %.0fs", tag, time.monotonic() - t0)


if __name__ == "__main__":
    main()
