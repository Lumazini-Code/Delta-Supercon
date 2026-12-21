# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Ingere o Alexandria completo (30 shards, ~5,07 M estruturas) no canonico.

Cada shard traz material_id, formula, energy, e_above_hull, band_gap, total_mag,
n_sites e structure (JSON pymatgen). A conversao para CIF custa ~4 ms por linha,
entao 5 M linhas em um processo so levam ~6 h: o script aceita --shards para
dividir o trabalho em Jobs paralelos (containers isolados, sem disputa de CPU).

Uso (dentro do Job):
    python job_alexandria.py --shards 0-4
    python job_alexandria.py --shards 5-9
"""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import logging
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

def _available_cpus():
    """vCPU reais do container (cota do cgroup), nao os cores do host.

    os.cpu_count() devolve os cores do HOST (64), nao a cota do Job (8 no
    cpu-upgrade): dimensionar o pool por ele cria 63 workers disputando 8
    cores e o resultado fica mais lento que serial.
    """
    p = Path("/sys/fs/cgroup/cpu.max")
    if p.exists():
        try:
            quota, period = p.read_text().split()
            if quota != "max":
                return max(1, int(int(quota) / int(period)))
        except Exception:
            pass
    q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    pr = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q.exists() and pr.exists():
        try:
            quota = int(q.read_text().strip())
            period = int(pr.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, int(quota / period))
        except Exception:
            pass
    return max(1, os.cpu_count() or 1)


def _worker_count(requested=0, reserve=1):
    """Workers do pool: cota real menos os cores reservados ao processo pai.

    O pai faz o trabalho serial (download, gzip, json.loads, pandas, upload),
    entao reservar 1 core evita que ele espere escalonamento.
    """
    total = _available_cpus()
    if requested and requested > 0:
        return max(1, min(requested, total))
    return max(1, total - reserve)



import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "alexandria"
VERSION = "sAlex-30shards"
CHUNK_ROWS = 20000
# Lote de linhas enviado a um worker: limita a memoria do Job.
BATCH_ROWS = 2000

PROPERTIES = [
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "formation_energy", "bulk_modulus", "shear_modulus", "eps_static",
    "magmom", "phonon_freq", "spacegroup", "structure_cif",
]
NUMERIC_PROPS = {
    "band_gap", "e_above_hull", "debye_T", "formation_energy", "bulk_modulus",
    "shear_modulus", "eps_static", "magmom", "DOS_EF", "lambda", "omega_log",
    "phonon_freq",
}
CANONICAL_COLUMNS = [
    "material_id", "source", "source_version", "source_hash", "formula_reduced",
    "spacegroup", "structure_cif", "family", "label_state", "Tc_K", "Tc_std",
    "n_measurements", "Tc_censoring_L", "pressure_GPa", "pressure_state",
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "missingness_mask", "quality_tier", "tc_flags", "n_structures", "split",
    "family_holdout", "also_in", "formation_energy", "bulk_modulus",
    "shear_modulus", "eps_static", "magmom", "phonon_freq", "prop_sources",
]
HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[xX](?![a-z])")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("alexandria")


def reduce_formula(formula):
    if not isinstance(formula, str):
        return None
    f = formula.strip()
    if not f or _PLACEHOLDER_RE.search(f):
        return None
    try:
        from pymatgen.core import Composition
        comp = Composition(f)
        if not comp or any(a <= 0 for a in comp.values()):
            return None
        if "X" in {str(e.symbol) for e in comp.elements}:
            return None
        return comp.reduced_formula
    except Exception:
        return None


def formula_elements(reduced):
    return {m.group(1) for m in _ELEM_RE.finditer(reduced)}


def infer_family(reduced):
    elems = formula_elements(reduced)
    if "Mo" in elems and ({"S", "Se", "Te"} & elems):
        return "chevrel"
    if "Cu" in elems and "O" in elems:
        return "cuprate"
    if "Fe" in elems and ({"As", "Se"} & elems):
        return "ferrite"
    if elems & HEAVY_FERMION_ELEMS:
        return "heavy_fermion"
    if "C" in elems and not ({"O"} & elems) and len(elems) <= 3:
        return "carbon"
    if "O" in elems:
        return "oxide"
    return "other"


def finalize(df, sha):
    df = df.copy()
    df["source"] = SOURCE
    df["source_version"] = VERSION
    df["source_hash"] = sha
    df["formula_reduced"] = df["formula_reduced"].astype(str)
    df = df[df["formula_reduced"].str.len() > 0].copy()

    df["family"] = df["formula_reduced"].map(infer_family)
    df["label_state"] = "unidentified"
    df["Tc_K"] = np.nan
    df["Tc_std"] = 0.0
    df["n_measurements"] = 0
    df["Tc_censoring_L"] = np.nan
    df["pressure_GPa"] = np.nan
    df["pressure_state"] = "absent"
    has_struct = df["structure_cif"].astype(str).str.len() > 0
    df["n_structures"] = np.where(has_struct, 1, 0)
    df["material_id"] = [
        hashlib.sha1((SOURCE + "|" + f).encode()).hexdigest()[:16]
        for f in df["formula_reduced"]
    ]

    def mask(row):
        m = 0
        for i, prop in enumerate(PROPERTIES):
            v = row.get(prop)
            if v is None:
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            if isinstance(v, str) and not v.strip():
                continue
            m |= 1 << i
        return m

    df["missingness_mask"] = [mask(r) for r in df.to_dict(orient="records")]

    def tier(row):
        hs = isinstance(row.get("structure_cif"), str) and bool(row["structure_cif"].strip())
        n = sum(1 for p_ in ("band_gap", "e_above_hull", "debye_T",
                             "formation_energy", "bulk_modulus")
                if pd.notna(row.get(p_)))
        if hs and n >= 3:
            return "A"
        if hs:
            return "B"
        if n >= 1:
            return "C"
        return "D"

    df["quality_tier"] = [tier(r) for r in df.to_dict(orient="records")]
    df["tc_flags"] = ""
    df["split"] = ""
    df["also_in"] = ""
    df["prop_sources"] = ""
    df["family_holdout"] = False
    for c in CANONICAL_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan if c in NUMERIC_PROPS else ""
    return df[CANONICAL_COLUMNS]


class BatchUploader:
    """Envia varias partes por commit: o Hub limita a 256 commits por hora."""

    def __init__(self, repo, prefix, batch_size=25):
        self.repo = repo
        self.prefix = prefix
        self.batch_size = batch_size
        self.pending = []
        self.dir = Path("/tmp/parts")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.commits = 0

    def add(self, df, name):
        p = self.dir / name
        df.to_parquet(p, index=False, compression="zstd")
        self.pending.append((p, self.prefix + "/" + name, len(df)))
        log.info("parte pronta %s linhas=%d bytes=%d (lote %d/%d)",
                 name, len(df), p.stat().st_size, len(self.pending), self.batch_size)
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        from huggingface_hub import CommitOperationAdd, HfApi

        ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(p))
               for p, rp, _ in self.pending]
        api = HfApi()
        for attempt in range(1, 6):
            try:
                api.create_commit(repo_id=self.repo, repo_type="dataset",
                                  operations=ops,
                                  commit_message="ingest " + self.prefix + ": "
                                                 + str(len(ops)) + " partes")
                break
            except Exception as e:
                msg = str(e)
                if "rate limit" in msg.lower():
                    log.warning("rate limit de commits; esperando 15 min")
                    time.sleep(900)
                    continue
                log.warning("commit falhou tentativa=%d err=%s", attempt, msg[:150])
                if attempt == 5:
                    raise
                time.sleep(10 * attempt)
        for p, rp, n in self.pending:
            log.info("enviado %s linhas=%d", rp, n)
            p.unlink(missing_ok=True)
        self.commits += 1
        self.pending = []


def _convert_rows(batch):
    """Worker: converte um lote de linhas (formula, structure JSON) em canonicas.

    Roda em processo separado. Recebe listas simples (nao o DataFrame inteiro)
    para o pickling ficar barato; devolve lista de dicts.
    """
    from pymatgen.core import Structure

    rows = []
    fail = 0
    for formula, structure, hull, gap, energy, mag in batch:
        red = reduce_formula(formula)
        if not red:
            continue
        cif = ""
        try:
            st = Structure.from_dict(json.loads(structure))
            cif = st.to(fmt="cif")
        except Exception:
            cif = ""
            fail += 1
        rows.append({
            "formula_reduced": red,
            "structure_cif": cif,
            "e_above_hull": hull,
            "band_gap": gap,
            "formation_energy": energy,
            "magmom": mag,
        })
    return rows, fail


def process_shard(i, repo, uploader, pool=None, workers=1):
    from huggingface_hub import hf_hub_download

    fn = "data/train-" + format(i, "05d") + "-of-00030.parquet"
    log.info("shard %d baixando %s", i, fn)
    p = hf_hub_download("atom-int-team/alexandria", fn, repo_type="dataset")
    df = pd.read_parquet(p)
    Path(p).unlink(missing_ok=True)
    log.info("shard %d linhas=%d", i, len(df))

    t0 = time.monotonic()
    cols = ["formula", "structure", "e_above_hull", "band_gap", "energy", "total_mag"]
    tuples = list(df[cols].itertuples(index=False, name=None))

    if pool is not None and workers > 1 and len(tuples) >= workers * 50:
        # Lotes de BATCH_ROWS processados em ondas de N lotes (N = workers):
        # limita a memoria (cada worker recebe so BATCH_ROWS linhas) e mantem
        # todos os workers ocupados ao mesmo tempo.
        rows = []
        fail = 0
        # Lote adaptativo: BATCH_ROWS e teto de memoria, mas se o shard for
        # pequeno o teto gera menos lotes que workers e a maioria fica ociosa.
        batch_size = max(200, min(BATCH_ROWS, -(-len(tuples) // workers)))
        batches = [tuples[i:i + batch_size] for i in range(0, len(tuples), batch_size)]
        for w0 in range(0, len(batches), workers):
            wave = batches[w0:w0 + workers]
            for part_rows, part_fail in pool.map(_convert_rows, wave):
                rows.extend(part_rows)
                fail += part_fail
            del wave
    else:
        rows, fail = _convert_rows(tuples)

    log.info("shard %d convertido rows=%d fail=%d em %.0fs",
             i, len(rows), fail, time.monotonic() - t0)

    out = pd.DataFrame(rows)
    if out.empty:
        return 0
    for c in NUMERIC_PROPS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = finalize(out, "alexandria-30shards")
    n = 0
    for part, start in enumerate(range(0, len(out), CHUNK_ROWS)):
        chunk = out.iloc[start:start + CHUNK_ROWS]
        name = "alexandria-s" + format(i, "02d") + "-part-" + format(part, "04d") + ".parquet"
        uploader.add(chunk, name)
        n += len(chunk)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="all", help="all, 0-4 ou 0,3,7")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--workers", type=int, default=0,
                    help="processos de parse; 0 = vCPU-1 (deixa 1 core para o pai)")
    args = ap.parse_args()

    t0 = time.monotonic()
    if args.shards == "all":
        chosen = list(range(30))
    elif "-" in args.shards:
        a, b = args.shards.split("-")
        chosen = list(range(int(a), int(b) + 1))
    else:
        chosen = [int(x) for x in args.shards.split(",")]

    log.info("inicio alexandria shards=%s (%d)", args.shards, len(chosen))
    uploader = BatchUploader(args.repo, "parts/alexandria")

    # os.cpu_count() devolve os cores do HOST (64), nao a cota do container
    # (8 no cpu-upgrade): dimensionar por ele cria 63 workers disputando 8
    # cores. cpu_quota le a cota real do cgroup e reserva 1 core para o pai.
    workers = _worker_count(args.workers)
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers)
        log.info("paralelizando com %d workers (cota=%d vCPU, host=%d)",
                 workers, _available_cpus(), os.cpu_count() or 0)

    total = 0
    for i in chosen:
        try:
            total += process_shard(i, args.repo, uploader, pool=pool, workers=workers)
        except Exception as e:
            log.error("shard %d falhou: %s", i, str(e)[:200])
        log.info("progresso linhas=%d elapsed=%.0fs", total, time.monotonic() - t0)
    if pool is not None:
        pool.shutdown(wait=True)
    uploader.flush()
    log.info("concluido linhas=%d commits=%d em %.0fs",
             total, uploader.commits, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
