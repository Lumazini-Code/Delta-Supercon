# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy", "pymatgen"]
# ///
"""Constroi os grafos do pretreino multi-tarefa e grava em shards no Hub.

Motivo (medido no piloto 50k): montar grafo custa ~3,7 s por 1000 estruturas
em 1 processo; 3,7 M em 1 processo seriam ~3,8 h. Cada shard vai para o Hub e
sai da memoria; com --skip-existing a retomada e por shard.

Saida (1 arquivo .npz por shard) em Lumazini-Code/delta-supercon-pretrain-graphs:
  z      int16   numero atomico por atomo (offset: node_off)
  src    int32   atomo de origem (indice GLOBAL)
  dst    int32   atomo destino (indice GLOBAL)
  dist   float16 distancia em A
  node_off int64 (n_shard+1) offset do atomo inicial por estrutura
  edge_off int64 (n_shard+1) offset da aresta inicial por estrutura
  y      float32 (n_shard, 4) alvos z-score (band_gap, e_above_hull,
                formation_energy, magmom)
  m      float32 (n_shard, 4) mascara por tarefa (1 onde ha valor)
  split  uint8   0=train 1=val 2=test
"""
import argparse
import io
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, HfApi

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("graphs")

TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom"]
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
CUTOFF = 8.0
MAX_DEG = 12
SRC_REPO = "Lumazini-Code/delta-supercon"
OUT_REPO = "Lumazini-Code/delta-supercon-pretrain-graphs"
SHARD_ROWS = 20000


def _one(cif):
    """CIF -> (z, src, dst, dist) ou None. Indices locais (0..n-1)."""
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
    shifts = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                shifts.append(cell[0] * a + cell[1] * b + cell[2] * c)
    shifts = np.array(shifts)
    all_pos = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    src, dst, dist = [], [], []
    for j in range(n):
        d = all_pos - pos[j]
        r = np.linalg.norm(d, axis=1)
        m = (r > 1e-6) & (r < CUTOFF)
        cand = np.where(m)[0]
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


def build_chunk(cifs):
    out = []
    for cif in cifs:
        out.append(_one(cif))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-rows", type=int, default=SHARD_ROWS)
    ap.add_argument("--out-prefix", default="graphs")
    args = ap.parse_args()

    t0 = time.monotonic()
    fs = HfFileSystem()
    files = sorted(f for f in fs.glob("datasets/" + SRC_REPO + "/canonical/**/*.parquet"))
    api = HfApi()
    api.create_repo(repo_id=OUT_REPO, repo_type="dataset", exist_ok=True,
                    private=False)
    have = set(api.list_repo_files(OUT_REPO, repo_type="dataset"))

    cols = ["structure_cif", "split"] + TASKS
    buf_cif, buf_y, buf_m, buf_split = [], [], [], []
    n_rows, shard_id = 0, 0
    t_b = time.monotonic()

    def flush():
        nonlocal buf_cif, buf_y, buf_m, buf_split, shard_id, t_b
        if not buf_cif:
            return
        name = "%s-%04d.npz" % (args.out_prefix, shard_id)
        if name in have:
            log.info("shard %s ja existe, pulando", name)
            shard_id += 1
            buf_cif, buf_y, buf_m, buf_split = [], [], [], []
            t_b = time.monotonic()
            return
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(build_chunk,
                                  [buf_cif[i:i + 200]
                                   for i in range(0, len(buf_cif), 200)]))
        flat = [g for part in results for g in part]
        z_l, src_l, dst_l, dist_l = [], [], [], []
        node_off, edge_off, keep = [0], [0], []
        for i, g in enumerate(flat):
            if g is None:
                continue
            z, src, dst, dist = g
            base = node_off[-1]
            z_l.append(z)
            src_l.append(src + base)
            dst_l.append(dst + base)
            dist_l.append(dist)
            node_off.append(node_off[-1] + len(z))
            edge_off.append(edge_off[-1] + len(src))
            keep.append(i)
        if not keep:
            log.warning("shard %s sem grafos validos", name)
            shard_id += 1
            buf_cif, buf_y, buf_m, buf_split = [], [], [], []
            return
        arr = {
            "z": np.concatenate(z_l).astype(np.int16),
            "src": np.concatenate(src_l).astype(np.int32),
            "dst": np.concatenate(dst_l).astype(np.int32),
            "dist": np.concatenate(dist_l).astype(np.float16),
            "node_off": np.array(node_off, dtype=np.int64),
            "edge_off": np.array(edge_off, dtype=np.int64),
            "y": np.array([buf_y[i] for i in keep], dtype=np.float32),
            "m": np.array([buf_m[i] for i in keep], dtype=np.float32),
            "split": np.array([buf_split[i] for i in keep], dtype=np.uint8),
        }
        p = Path("/tmp/" + name)
        np.savez_compressed(p, **arr)
        api.upload_file(path_or_fileobj=str(p), path_in_repo=name,
                        repo_id=OUT_REPO, repo_type="dataset",
                        commit_message="grafos %s n=%d" % (name, len(keep)))
        log.info("shard %s: estruturas=%d atomos=%d arestas=%d bytes=%d (%.0fs)",
                 name, len(keep), len(arr["z"]), len(arr["src"]), p.stat().st_size,
                 time.monotonic() - t_b)
        shard_id += 1
        buf_cif, buf_y, buf_m, buf_split = [], [], [], []
        t_b = time.monotonic()

    for f in files:
        with fs.open(f, "rb") as fh:
            df = pq.read_table(fh, columns=cols).to_pandas()
        df = df[df["structure_cif"].astype(str).str.len() > 0]
        df = df[df[TASKS].notna().any(axis=1)]
        for _, r in df.iterrows():
            buf_cif.append(r["structure_cif"])
            buf_y.append([float(r[t]) if r[t] == r[t] else np.nan
                          for t in TASKS])
            buf_m.append([1.0 if r[t] == r[t] else 0.0 for t in TASKS])
            buf_split.append(SPLIT_ID.get(r["split"], 0))
            n_rows += 1
            if len(buf_cif) >= args.shard_rows:
                flush()
                if args.limit and n_rows >= args.limit:
                    break
        if args.limit and n_rows >= args.limit:
            break
        log.info("acumulado estruturas=%d shards=%d (%.0fs)",
                 n_rows, shard_id, time.monotonic() - t0)
    flush()
    log.info("concluido estruturas=%d shards=%d em %.0fs", n_rows, shard_id,
             time.monotonic() - t0)


if __name__ == "__main__":
    main()
