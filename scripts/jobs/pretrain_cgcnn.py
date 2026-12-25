# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy", "torch",
#                "pymatgen", "scikit-learn"]
# ///
"""Pretreino multi-tarefa CGCNN nos rotulos DFT do Delta-SuperCon.

Implementacao enxuta do CGCNN (atom_fea_len=64, n_conv=3, h_fea_len=128):
- no = atomo (one-hot do elemento, 92 dims)
- aresta = par dentro de cutoff 8 A, atributo = RBF gaussiano da distancia (41)
- convolucao com gate (sigmoide x tanh), pooling por soma
- cabecas: band_gap, e_above_hull, formation_energy, magmom (NLL gaussiana
  heteroscedastica: mu e log sigma), loss mascarada por tarefa

Uso: python pretrain_cgcnn.py --data /data/pilot_50k.parquet --epochs 3
"""
import argparse
import json
import logging
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("cgcnn")

TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom"]
CUTOFF = 8.0
N_RBF = 41
MAX_DEG = 12


# ---------------------------------------------------------------- dados
def build_graphs(df, elem_map):
    """Converte CIF -> lista de grafos (node idx, edge idx, edge_attr)."""
    from pymatgen.io.cif import CifParser

    graphs = []
    for i, cif in enumerate(df["structure_cif"].tolist()):
        try:
            s = CifParser.from_str(cif).parse_structures(primitive=False)[0]
        except Exception:
            graphs.append(None)
            continue
        # celula nao periodica: replicar para pegar vizinhos
        pos = np.array(s.cart_coords)
        cell = np.array(s.lattice.matrix)
        nums = np.array([site.species.elements[0].Z for site in s])
        # replica 3x3x3 para vizinhos
        reps = []
        shifts = []
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for c in (-1, 0, 1):
                    shifts.append(cell[0] * a + cell[1] * b + cell[2] * c)
        shifts = np.array(shifts)
        n_rep = len(pos) * len(shifts)
        if n_rep <= 1:
            graphs.append(None)
            continue
        all_pos = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        all_nums = np.tile(nums, len(shifts))
        # origem = celula (a=0,b=0,c=0) que e index 13 do shifts (ordem 3x3x3: -1..1)
        idx0 = 13 * len(pos)
        src, dst, dist, dvec = [], [], [], []
        for j in range(len(pos)):
            p = pos[j]
            d = all_pos - p
            r = np.linalg.norm(d, axis=1)
            m = (r > 1e-6) & (r < CUTOFF)
            cand = np.where(m)[0]
            if len(cand) == 0:
                continue
            order = np.argsort(r[cand])[:MAX_DEG]
            sel = cand[order]
            for k in sel:
                src.append(j)
                # indice do atomo na celula original (k % n_atoms)
                dst.append(int(k % len(pos)))
                dist.append(r[k])
                dvec.append(d[k])
        if not src:
            graphs.append(None)
            continue
        g = {
            "n": len(pos),
            "elems": nums,
            "src": np.array(src, dtype=np.int64),
            "dst_node": np.array(dst, dtype=np.int64),
            "dist": np.array(dist, dtype=np.float64),
        }
        graphs.append(g)
    return graphs


def rbf(dist):
    centers = np.linspace(0.0, CUTOFF, N_RBF)
    gamma = 1.0 / (centers[1] - centers[0])
    d = dist[:, None] - centers[None, :]
    return np.exp(-gamma * d ** 2)


# ---------------------------------------------------------------- modelo
N_ELEM = 119  # Z de 1 a 118


class CGC(nn.Module):
    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_tasks=4):
        super().__init__()
        self.embed = nn.Linear(N_ELEM, atom_fea_len)
        self.convs = nn.ModuleList()
        for _ in range(n_conv):
            self.convs.append(nn.Linear(2 * atom_fea_len + N_RBF,
                                        atom_fea_len))
        self.fc1 = nn.Linear(atom_fea_len, h_fea_len)
        self.heads = nn.ModuleList([nn.Linear(h_fea_len, 2)
                                    for _ in range(n_tasks)])
        self.log_sigma = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, graphs):
        atom_fea = self.embed(graphs["onehot"])
        deg = torch.zeros(graphs["n_atom"], device=atom_fea.device)
        deg.index_add_(0, graphs["src"], torch.ones_like(graphs["src"],
                      dtype=atom_fea.dtype))
        deg = deg.clamp_min(1.0).unsqueeze(1)
        for conv in self.convs:
            src, dst, eattr = graphs["src"], graphs["dst"], graphs["eattr"]
            nei = atom_fea[dst]
            z = torch.cat([atom_fea[src], nei, eattr], dim=1)
            z = F.softplus(conv(z))
            gate = torch.sigmoid(z) * z
            new = atom_fea.clone()
            new.index_add_(0, src, gate)
            # media por grau: somar 12 vizinhos em 3 camadas amplifica 12^3
            atom_fea = F.softplus(new / deg)
        pooled = torch.zeros(graphs["batch_n"], atom_fea.shape[1],
                             device=atom_fea.device)
        pooled.index_add_(0, graphs["batch"], atom_fea)
        pooled = pooled / graphs["deg_struct"].unsqueeze(1).clamp_min(1.0)
        h = F.softplus(self.fc1(pooled))
        out = [head(h) for head in self.heads]
        return torch.stack(out, dim=1)


def collate(graphs, y, device):
    onehot, srcs, dsts, eattrs, batch = [], [], [], [], []
    off = 0
    for i, g in enumerate(graphs):
        idx = np.clip(g["elems"] - 1, 0, N_ELEM - 1)
        oh = np.zeros((g["n"], N_ELEM), dtype=np.float32)
        oh[np.arange(g["n"]), idx] = 1.0
        onehot.append(oh)
        srcs.append(g["src"] + off)
        dsts.append(g["dst_node"] + off)
        eattrs.append(rbf(g["dist"]).astype(np.float32))
        batch.append(np.full(g["n"], i, dtype=np.int64))
        off += g["n"]
    d = {
        "onehot": torch.from_numpy(np.concatenate(onehot)).to(device),
        "src": torch.from_numpy(np.concatenate(srcs)).to(device),
        "dst": torch.from_numpy(np.concatenate(dsts)).to(device),
        "eattr": torch.from_numpy(np.concatenate(eattrs)).to(device),
        "batch": torch.from_numpy(np.concatenate(batch)).to(device),
        "batch_n": len(graphs),
        "n_atom": off,
        "deg_struct": torch.tensor([g["n"] for g in graphs],
                                   dtype=torch.float32, device=device),
    }
    return d


def hetero_nll(pred, target, mask):
    """NLL gaussiana heteroscedastica mascarada por tarefa."""
    mu = pred[:, :, 0]
    log_sigma = pred[:, :, 1].clamp(-6.0, 3.0)
    sigma = torch.exp(log_sigma).clamp_min(1e-3)
    nll = (target - mu) ** 2 / (2 * sigma ** 2) + log_sigma
    nll = nll * mask
    return nll.sum() / mask.sum().clamp_min(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/pilot_50k.parquet")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    data_path = args.data
    if not os.path.exists(data_path):
        from huggingface_hub import hf_hub_download
        data_path = hf_hub_download(
            "Lumazini-Code/delta-supercon-pretrain-pilot",
            "pilot_50k.parquet", repo_type="dataset")
        log.info("baixado do Hub: %s", data_path)
    df = pd.read_parquet(data_path)
    if args.limit:
        # limite estratificado por split: o arquivo comeca pelo test, entao
        # iloc[:limit] deixaria zero linhas de treino (medias NaN).
        # loop explicito: groupby.apply perde a coluna split em pandas 2.3.
        parts = []
        for split, g in df.groupby("split"):
            n = max(1, int(round(args.limit * len(g) / len(df))))
            parts.append(g.sample(n=min(n, len(g)), random_state=42))
        df = pd.concat(parts, ignore_index=True)
        log.info("amostra limitada: %s", df["split"].value_counts().to_dict())
    log.info("linhas=%d tarefas=%s", len(df),
             {t: int(df[t].notna().sum()) for t in TASKS})

    # alvos normalizados (z-score por tarefa no treino)
    mu_t = {t: float(df.loc[df["split"] == "train", t].mean()) for t in TASKS}
    sd_t = {t: float(df.loc[df["split"] == "train", t].std() or 1.0)
            for t in TASKS}
    y = np.zeros((len(df), len(TASKS)), dtype=np.float32)
    m = np.zeros((len(df), len(TASKS)), dtype=np.float32)
    for j, t in enumerate(TASKS):
        v = pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        y[ok, j] = (v[ok] - mu_t[t]) / sd_t[t]
        m[ok, j] = 1.0
    log.info("medias treino=%s", {t: round(mu_t[t], 3) for t in TASKS})

    log.info("montando grafos...")
    graphs = build_graphs(df, None)
    keep = [i for i, g in enumerate(graphs) if g is not None]
    log.info("grafos ok=%d/%d em %.0fs", len(keep), len(df),
             time.monotonic() - t0)
    graphs = [graphs[i] for i in keep]
    y = y[keep]
    m = m[keep]
    splits = df["split"].to_numpy()[keep]

    tr = np.where(splits == "train")[0]
    va = np.where(splits == "val")[0]
    log.info("train=%d val=%d", len(tr), len(va))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s", dev, torch.__version__)
    model = CGC(n_tasks=len(TASKS)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        model.train()
        idx = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(idx), args.batch):
            b = idx[i:i + args.batch]
            gs = [graphs[j] for j in b]
            d = collate(gs, None, dev)
            tgt = torch.from_numpy(y[b]).to(dev)
            msk = torch.from_numpy(m[b]).to(dev)
            pred = model(d)
            loss = hetero_nll(pred, tgt, msk)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
            if nb % 100 == 0:
                log.info("ep=%d step=%d loss=%.4f", ep, nb, tot / nb)
        log.info("ep=%d train_loss=%.4f (%.0fs)", ep, tot / nb,
                 time.monotonic() - t0)

        # validacao: MAE por tarefa (desnormalizada)
        model.eval()
        maes = {t: [] for t in TASKS}
        base = {t: [] for t in TASKS}
        with torch.no_grad():
            for i in range(0, len(va), args.batch):
                b = va[i:i + args.batch]
                gs = [graphs[j] for j in b]
                d = collate(gs, None, dev)
                pred = model(d).cpu().numpy()[:, :, 0]
                for j, t in enumerate(TASKS):
                    mj = m[b, j] > 0
                    if mj.sum() == 0:
                        continue
                    p = pred[mj, j] * sd_t[t] + mu_t[t]
                    tv = y[b, j][mj] * sd_t[t] + mu_t[t]
                    maes[t].append(np.abs(p - tv))
                    base[t].append(np.abs(mu_t[t] - tv))
        for t in TASKS:
            if maes[t]:
                log.info("  val %-16s MAE=%.4f baseline=%.4f", t,
                         float(np.concatenate(maes[t]).mean()),
                         float(np.concatenate(base[t]).mean()))

    torch.save(model.state_dict(), "/tmp/pretrain_cgcnn.pt")
    log.info("salvo /tmp/pretrain_cgcnn.pt (%.0fs)", time.monotonic() - t0)


if __name__ == "__main__":
    main()
