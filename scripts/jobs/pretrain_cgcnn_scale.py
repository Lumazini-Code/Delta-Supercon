# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "huggingface_hub"]
# ///
"""Pretreino multi-tarefa CGCNN em escala (3,7 M estruturas) com early stopping.

Le os shards de grafos de Lumazini-Code/delta-supercon-pretrain-graphs (1 .npz
por shard, estruturas com offsets de atomo e aresta). Normaliza cada tarefa
(z-score do split de treino) e guarda o melhor modelo pela metrica de val:

  score = media dos MAE normalizados das tarefas (menor = melhor)

Géron, cap. 4 "Early Stopping": parar quando o erro de validacao atinge o
minimo e volta a subir. Parametros: --patience (epocas sem melhora) e
--min-delta. O melhor estado fica em memoria (sem copia no disco por epoca).
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem, HfApi

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("cgcnn_scale")

TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom"]
N_ELEM = 119
N_RBF = 41
CUTOFF = 8.0
REPO = "Lumazini-Code/delta-supercon-pretrain-graphs"


# --------------------------------------------------------------- modelo
class CGC(nn.Module):
    def __init__(self, atom_fea_len=64, n_conv=3, h_fea_len=128, n_tasks=4):
        super().__init__()
        self.embed = nn.Linear(N_ELEM, atom_fea_len)
        self.convs = nn.ModuleList([
            nn.Linear(2 * atom_fea_len + N_RBF, atom_fea_len)
            for _ in range(n_conv)])
        self.fc1 = nn.Linear(atom_fea_len, h_fea_len)
        self.heads = nn.ModuleList([nn.Linear(h_fea_len, 2)
                                    for _ in range(n_tasks)])

    def forward(self, z, src, dst, eattr, batch, deg_node, deg_struct, n):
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
            # No isolado (grau 0) existe nos grafos (25 nos no shard 62):
            # dividir por 0 da inf e a loss vira nan. Clamp como no pooling.
            atom_fea = F.softplus(new / deg_node.unsqueeze(1).clamp_min(1.0))
        pooled = torch.zeros(n, atom_fea.shape[1], device=atom_fea.device)
        pooled.index_add_(0, batch, atom_fea)
        pooled = pooled / deg_struct.unsqueeze(1).clamp_min(1.0)
        h = F.softplus(self.fc1(pooled))
        return torch.stack([head(h) for head in self.heads], dim=1)


def hetero_nll(pred, tgt, msk):
    mu = pred[:, :, 0]
    ls = pred[:, :, 1].clamp(-6.0, 3.0)
    sig = torch.exp(ls).clamp_min(1e-3)
    # Alvo mascarado pode ser NaN (ausente) ou inf: nan * 0 = nan, entao o
    # valor e neutralizado ANTES de multiplicar pela mascara.
    tgt = torch.where(torch.isfinite(tgt), tgt, torch.zeros_like(tgt))
    nll = (tgt - mu) ** 2 / (2 * sig ** 2) + ls
    return (nll * msk).sum() / msk.sum().clamp_min(1.0)


# --------------------------------------------------------------- shards
def rbf(dist):
    centers = torch.linspace(0.0, CUTOFF, N_RBF)
    gamma = 1.0 / (centers[1] - centers[0])
    d = dist[:, None] - centers[None, :]
    return torch.exp(-gamma * d ** 2)


class Shard:
    def __init__(self, npz):
        self.z = torch.from_numpy(npz["z"].astype(np.int64))
        self.src = torch.from_numpy(npz["src"].astype(np.int64))
        self.dst = torch.from_numpy(npz["dst"].astype(np.int64))
        self.dist = torch.from_numpy(npz["dist"].astype(np.float32))
        self.node_off = npz["node_off"].astype(np.int64)
        self.edge_off = npz["edge_off"].astype(np.int64)
        self.y = npz["y"].astype(np.float32)
        self.m = npz["m"].astype(np.float32)
        # Alvo nao finito (inf do GNoME em band_gap) nao pode entrar na loss:
        # z-score de inf vira nan e contamina pesos, loss e MAE. Anula a mascara.
        bad = ~np.isfinite(self.y)
        if bad.any():
            log.warning("shard com %d alvos nao finitos: mascarados", int(bad.sum()))
            self.m = self.m.copy()
            self.m[bad] = 0.0
        self.split = npz["split"].astype(np.int64)
        self.n = len(self.y)

    def batch(self, idx):
        """Monta tensores para um lote de indices de estrutura."""
        zs, ss, ds, dss, bs = [], [], [], [], []
        noff = 0
        for k, i in enumerate(idx):
            n0, n1 = self.node_off[i], self.node_off[i + 1]
            e0, e1 = self.edge_off[i], self.edge_off[i + 1]
            zs.append(self.z[n0:n1])
            ss.append(self.src[e0:e1] - n0 + noff)
            ds.append(self.dst[e0:e1] - n0 + noff)
            dss.append(self.dist[e0:e1])
            bs.append(torch.full((n1 - n0,), k, dtype=torch.long))
            noff += n1 - n0
        return (torch.cat(zs), torch.cat(ss), torch.cat(ds),
                torch.cat(dss), torch.cat(bs), noff, len(idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--out", default="/tmp/pretrain_scale.pt")
    ap.add_argument("--stats", default="/tmp/pretrain_scale.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    from huggingface_hub import hf_hub_download, list_repo_files
    allf = [n for n in list_repo_files(REPO, repo_type="dataset")
            if n.endswith(".npz") and not n.startswith("test-")]
    names = sorted(allf)
    # o glob pega graphs-0000.. que sao do split test (ordem alfabetica do
    # canonical). Filtrar shards com estrutura de treino/val antes de cortar.
    keep, counts = [], []
    for n in names:
        p = hf_hub_download(REPO, n, repo_type="dataset")
        sp = np.load(p)["split"]
        ntr = int((sp == 0).sum()); nva = int((sp == 1).sum())
        # shard e treino OU val: os arquivos do canonical vem em blocos
        # (test, depois train, depois val), entao um shard puro de treino tem
        # nva=0 e precisa entrar do mesmo jeito.
        if ntr > 0 or nva > 0:
            keep.append(p); counts.append((n, ntr, nva))
        else:
            log.info("shard %s so test (tr=%d va=%d), ignorado", n, ntr, nva)
        if args.max_shards and len(keep) >= args.max_shards:
            break
    log.info("shards com treino ou val=%d (tr=%d va=%d)", len(keep),
             sum(c[1] for c in counts), sum(c[2] for c in counts))
    files = keep
    if not files:
        log.error("nenhum shard com treino e val"); return
    if args.max_shards:
        files = files[:args.max_shards]
    log.info("shards=%d", len(names))


    # primeira passada: z-score por tarefa no treino (streaming por shard).
    # So valores finitos entram: um inf (GNoME grava Bandgap=inf) faz mu=inf,
    # o z-score virar nan e a loss/MAE/score sairem nan sem erro nenhum.
    sums = np.zeros(len(TASKS)); n_val = np.zeros(len(TASKS))
    n_nonfinite = np.zeros(len(TASKS))
    for f in files:
        npz = np.load(f)
        y, m, sp = npz["y"], npz["m"], npz["split"]
        tr = sp == 0
        for j in range(len(TASKS)):
            sel = (m[tr, j] > 0)
            v = y[tr, j][sel]
            fin = np.isfinite(v)
            n_nonfinite[j] += int((~fin).sum())
            v = v[fin]
            sums[j] += v.sum(); n_val[j] += len(v)
    if n_nonfinite.any():
        log.warning("alvos nao finitos ignorados no z-score: %s",
                    {TASKS[j]: int(n_nonfinite[j]) for j in range(len(TASKS))
                     if n_nonfinite[j]})
    mu_t = sums / np.maximum(n_val, 1)
    # segunda passada para o desvio (precisa da media)
    sq = np.zeros(len(TASKS))
    for f in files:
        npz = np.load(f)
        y, m, sp = npz["y"], npz["m"], npz["split"]
        tr = sp == 0
        for j in range(len(TASKS)):
            v = y[tr, j][m[tr, j] > 0]
            v = v[np.isfinite(v)]
            sq[j] += ((v - mu_t[j]) ** 2).sum()
    sd_t = np.sqrt(sq / np.maximum(n_val, 1))
    sd_t = np.where(sd_t > 0, sd_t, 1.0)
    log.info("media treino=%s sd=%s", mu_t.round(3).tolist(), sd_t.round(3).tolist())
    if not (np.isfinite(mu_t).all() and np.isfinite(sd_t).all()):
        log.error("estatisticas nao finitas (mu=%s sd=%s) -- abortando antes de "
                  "treinar com nan", mu_t.tolist(), sd_t.tolist())
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s", dev, torch.__version__)
    model = CGC().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best = {"score": float("inf"), "epoch": -1}
    best_state = None
    patience = 0
    rng = np.random.default_rng(0)
    history = []

    for ep in range(args.epochs):
        te = time.monotonic()
        tot, nb = 0.0, 0
        for f in files:
            npz = np.load(f)
            sh = Shard(npz)
            y_n = np.zeros_like(sh.y)
            for j in range(len(TASKS)):
                y_n[:, j] = (sh.y[:, j] - mu_t[j]) / sd_t[j]
            tr_idx = np.where(sh.split == 0)[0]
            if len(tr_idx) == 0:
                continue
            rng.shuffle(tr_idx)
            for i in range(0, len(tr_idx), args.batch):
                b = tr_idx[i:i + args.batch]
                z, s, d, dd, bb, noff, nb_s = sh.batch(b)
                # deg_node por batch
                deg = torch.zeros(noff, device=dev)
                deg.index_add_(0, s.to(dev), torch.ones(len(s), device=dev))
                dgs = torch.tensor([sh.node_off[j + 1] - sh.node_off[j]
                                    for j in b], dtype=torch.float32, device=dev)
                pred = model(z.to(dev), s.to(dev), d.to(dev), rbf(dd).to(dev),
                             bb.to(dev), deg, dgs, nb_s)
                tgt = torch.from_numpy(y_n[b]).to(dev)
                msk = torch.from_numpy(sh.m[b]).to(dev)
                loss = hetero_nll(pred, tgt, msk)
                if not torch.isfinite(loss):
                    log.error("loss nao finita (ep=%d shard=%s step=%d) -- abortando",
                              ep, os.path.basename(f), i // args.batch)
                    return
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nb += 1
        # validacao (MAE normalizado medio por tarefa)
        model.eval()
        errs = [[] for _ in TASKS]
        base = [[] for _ in TASKS]
        with torch.no_grad():
            for f in files:
                npz = np.load(f)
                sh = Shard(npz)
                va = np.where(sh.split == 1)[0]
                if len(va) == 0:
                    continue
                y_n = np.zeros_like(sh.y)
                for j in range(len(TASKS)):
                    y_n[:, j] = (sh.y[:, j] - mu_t[j]) / sd_t[j]
                for i in range(0, len(va), args.batch):
                    b = va[i:i + args.batch]
                    z, s, d, dd, bb, noff, nb_s = sh.batch(b)
                    deg = torch.zeros(noff, device=dev)
                    deg.index_add_(0, s.to(dev), torch.ones(len(s), device=dev))
                    dgs = torch.tensor([sh.node_off[j + 1] - sh.node_off[j]
                                        for j in b], dtype=torch.float32, device=dev)
                    p = model(z.to(dev), s.to(dev), d.to(dev), rbf(dd).to(dev),
                              bb.to(dev), deg, dgs, nb_s)[:, :, 0].cpu().numpy()
                    for j in range(len(TASKS)):
                        mj = sh.m[b, j] > 0
                        if mj.sum() == 0:
                            continue
                        errs[j].append(np.abs(p[mj, j] - y_n[b, j][mj]))
                        base[j].append(np.abs(0.0 - y_n[b, j][mj]))
        maes = [float(np.concatenate(e).mean()) if e else float("nan") for e in errs]
        bases = [float(np.concatenate(e).mean()) if e else float("nan") for e in base]
        score = float(np.nanmean(maes))
        log.info("ep=%d loss=%.4f score=%.4f maes=%s bases=%s (%.0fs)",
                 ep, tot / max(nb, 1), score,
                 [round(x, 3) for x in maes], [round(x, 3) for x in bases],
                 time.monotonic() - te)
        history.append({"epoch": ep, "loss": tot / max(nb, 1), "score": score,
                        "maes": maes, "bases": bases})
        if score < best["score"] - args.min_delta:
            best = {"score": score, "epoch": ep}
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
            log.info("  novo melhor (ep=%d score=%.4f)", ep, score)
        else:
            patience += 1
            log.info("  sem melhora (%d/%d)", patience, args.patience)
            if patience >= args.patience:
                log.info("early stopping na epoca %d (melhor %d)", ep, best["epoch"])
                break
        model.train()

    if best_state:
        model.load_state_dict(best_state)
    torch.save({"state": model.state_dict(), "mu": mu_t.tolist(),
                "sd": sd_t.tolist(), "best": best}, args.out)
    with open(args.stats, "w") as fh:
        json.dump({"best": best, "history": history, "mu": mu_t.tolist(),
                   "sd": sd_t.tolist(), "tasks": TASKS,
                   "shards": len(files)}, fh, indent=1)
    log.info("salvo %s (best epoch %d score %.4f) em %.0fs", args.out,
             best["epoch"], best["score"], time.monotonic() - t0)

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.upload_file(path_or_fileobj=args.out,
                    path_in_repo="pretrain_cgcnn_scale.pt",
                    repo_id="Lumazini-Code/delta-supercon-pretrain-graphs",
                    repo_type="dataset", commit_message="modelo pretreino escala")
    api.upload_file(path_or_fileobj=args.stats,
                    path_in_repo="pretrain_cgcnn_scale.json",
                    repo_id="Lumazini-Code/delta-supercon-pretrain-graphs",
                    repo_type="dataset", commit_message="stats pretreino escala")
    log.info("enviado ao Hub")


if __name__ == "__main__":
    main()
