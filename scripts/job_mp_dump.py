# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
#   "ijson",
# ]
# ///
"""Ingere o dump completo do Materials Project (all_mp_tasks) no dataset canonico.

O dump e um zip64 de 14,1 GB no Figshare com 263 entradas .json.gz, cada uma
cobrindo uma faixa de material_id. Cada entrada e um dict COLUNAR:

    {task_id: {"0": "mp-...", "1": ...}, completed_at: {...},
     formula_pretty: {...}, nsites: {...}, tags: {...},
     calcs_reversed: {"0": [calc, ...], ...}}

O que interessa por material: formula_pretty, structure (lattice + sites),
energy_per_atom, bandgap, is_metal, efermi, epsilon_static, total_magnetization.

Estrategia: baixa UMA entrada por vez (range HTTP), processa, grava as partes e
libera a memoria. Nada e escrito na maquina do usuario: as partes vao direto ao
Hub por upload_file.

Uso (dentro do Job):
    python job_mp_dump.py --shards 0-4
    python job_mp_dump.py --shards all
"""

from __future__ import annotations

import argparse
import gzip
import os
import hashlib
import io
import json
import logging
import re
import sys
import time
import urllib.request
import zipfile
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

URL = "https://api.figshare.com/v2/file/download/43350447"
REPO = "Lumazini-Code/delta-supercon"
CHUNK_ROWS = 20000
UA = {"User-Agent": "delta-supercon/0.1 (mp dump ingest)"}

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
log = logging.getLogger("mp_dump")


class HttpFile(io.RawIOBase):
    """File-like sobre HTTP range: o zipfile le so o diretorio e os cabecalhos."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(
            self.url, headers={**UA, "Range": "bytes=%d-%d" % (self.pos, end)})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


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


def _parse_keys(sub):
    """Worker: converte um sub-dict colunar em linhas canonicas.

    Roda em processo separado (ProcessPoolExecutor). Recebe apenas a fatia das
    chaves que lhe cabe, nao o shard inteiro, para o pickling ficar barato.
    """
    from pymatgen.core import Structure

    ids = sub.get("task_id", {})
    formulas = sub.get("formula_pretty", {})
    calcs = sub.get("calcs_reversed", {})
    rows = []
    for key in ids:
        tid = ids[key]
        red = reduce_formula(formulas.get(key))
        if not red:
            continue
        cr = calcs.get(key) or []
        if not cr:
            continue
        out = (cr[0].get("output") or {})
        cif = ""
        sg = ""
        try:
            st = Structure.from_dict(out["structure"])
            cif = st.to(fmt="cif")
            sg = str(st.get_space_group_info()[1])
        except Exception:
            cif = ""
        eps = out.get("epsilon_static") or []
        mag = (out.get("outcar") or {}).get("total_magnetization")
        rows.append({
            "formula_reduced": red,
            "spacegroup": sg,
            "structure_cif": cif,
            "band_gap": out.get("bandgap"),
            "formation_energy": out.get("energy_per_atom"),
            "eps_static": eps[0] if isinstance(eps, list) and eps else np.nan,
            "magmom": mag,
            # efermi e a ENERGIA de Fermi (eV), nao a densidade de estados no
            # nivel de Fermi. Vai em coluna propria; DOS_EF continua ausente.
            "efermi": out.get("efermi"),
            "source_id": tid,
        })
    return rows


def _iter_column(dec, column):
    """Itera uma coluna do dict colunar sem carregar o shard inteiro.

    Recebe o buffer JA descomprimido (descomprimir uma vez so) e usa ijson em
    streaming: o dict completo custaria centenas de MB a GB, o streaming
    devolve um valor por vez.
    """
    import ijson

    for _, value in ijson.kvitems(dec, column):
        yield value


def _parse_records(batch):
    """Worker: converte uma lista de (task_id, formula, calcs) em linhas.

    Recebe apenas o necessario por material (nao o dict colunar inteiro), o que
    mantem o pickle pequeno e a memoria do worker limitada ao lote.
    """
    from pymatgen.core import Structure

    rows = []
    for tid, formula, cr in batch:
        red = reduce_formula(formula)
        if not red:
            continue
        if not cr:
            continue
        out = (cr[0].get("output") or {})
        cif = ""
        sg = ""
        try:
            st = Structure.from_dict(out["structure"])
            cif = st.to(fmt="cif")
            sg = str(st.get_space_group_info()[1])
        except Exception:
            cif = ""
        eps = out.get("epsilon_static") or []
        mag = (out.get("outcar") or {}).get("total_magnetization")
        rows.append({
            "formula_reduced": red,
            "spacegroup": sg,
            "structure_cif": cif,
            "band_gap": out.get("bandgap"),
            "formation_energy": out.get("energy_per_atom"),
            "eps_static": eps[0] if isinstance(eps, list) and eps else np.nan,
            "magmom": mag,
            # efermi e a ENERGIA de Fermi (eV), nao a densidade de estados no
            # nivel de Fermi. Vai em coluna propria; DOS_EF continua ausente.
            "efermi": out.get("efermi"),
            "source_id": tid,
        })
    return rows


def _slice_columnar(obj, keys):
    """Extrai um sub-dict colunar so com as chaves pedidas.

    Copia apenas as chaves do lote, nunca o shard inteiro: calcs_reversed e o
    grosso do payload e duplicar o dict por worker estoura a RAM do Job.
    """
    sub = {}
    for col, val in obj.items():
        if isinstance(val, dict):
            sub[col] = {k: val[k] for k in keys if k in val}
    return sub


# Lote de chaves por tarefa enviada a um worker. Limita a memoria: cada
# worker recebe so este pedaco de calcs_reversed, nunca o shard inteiro.
# 200 e conservador de proposito: calcs_reversed carrega ionic_steps com
# forcas e pode ter centenas de KB por material, entao o que importa e o
# total EM VOO (workers x BATCH_KEYS), nao o tamanho do lote isolado.
BATCH_KEYS = 200


def parse_entry(raw, source, version, sha, pool=None, workers=1):
    """Converte uma entrada .json.gz (dict colunar) em linhas canonicas.

    A descompressao e o json.loads ficam no processo pai (sao C e rapidos); o
    trabalho caro (pymatgen -> CIF, ~9 ms por material) vai para os workers.

    O envio e feito em lotes de BATCH_KEYS chaves. Fatiar o shard inteiro por
    worker (uma copia do dict por processo) estourava a RAM do Job: um shard de
    156 MB comprimido vira centenas de MB de dict e cada copia duplica isso.
    """
    # Streaming com ijson em 3 passadas sobre o MESMO buffer comprimido.
    # json.loads do shard inteiro criava um dict de ~13 GB (medido: 16,6 MB
    # comprimido -> 1,4 GB de RSS) e o Job morria por SIGKILL no maior shard.
    # Cada passada re-descomprime (0,2 s) e devolve so uma coluna por vez.
    # gzip.GzipFile sobre o buffer comprimido: descomprime sob demanda em vez
    # de materializar o shard inteiro descomprimido (que no maior shard passa
    # de 1 GB e, somado aos lotes em voo, estourava a RAM do Job).
    dec = gzip.GzipFile(fileobj=io.BytesIO(raw))
    ids = list(_iter_column(dec, "task_id"))
    if not ids:
        return pd.DataFrame()
    dec.seek(0)
    formulas = list(_iter_column(dec, "formula_pretty"))
    dec.seek(0)

    rows = []
    batch = []
    # Nao adaptar para cima: o teto existe para limitar a memoria total em voo
    # (workers x batch_size). Adaptar pelo tamanho do shard fazia o lote
    # crescer ate o shard inteiro e o Job morrer por SIGKILL.
    batch_size = BATCH_KEYS
    pending = []

    def _flush_wave():
        nonlocal rows
        if not pending:
            return
        if pool is not None and workers > 1:
            for part in pool.map(_parse_records, pending):
                rows.extend(part)
        else:
            for b in pending:
                rows.extend(_parse_records(b))
        pending.clear()

    for i, calc in enumerate(_iter_column(dec, "calcs_reversed")):
        if i >= len(ids):
            break
        batch.append((ids[i], formulas[i] if i < len(formulas) else None, calc))
        if len(batch) >= batch_size:
            pending.append(batch)
            batch = []
            if len(pending) >= workers:
                _flush_wave()
    if batch:
        pending.append(batch)
    _flush_wave()
    del dec

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in NUMERIC_PROPS | {"efermi"}:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def finalize(df, source, version, sha):
    df = df.copy()
    df["source"] = source
    df["source_version"] = version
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
        hashlib.sha1((source + "|" + f).encode()).hexdigest()[:16]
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
    # efermi e coluna extra (nao esta no esquema canonico, mas e util)
    return df[CANONICAL_COLUMNS + ["efermi"]]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="all", help="all ou 0-4 ou 0,3,7")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--workers", type=int, default=0,
                    help="processos de parse; 0 = vCPU-1 (deixa 1 core para o pai)")
    args = ap.parse_args()

    t0 = time.monotonic()
    log.info("inicio mp_dump shards=%s", args.shards)

    f = io.BufferedReader(HttpFile(URL), buffer_size=1 << 20)
    z = zipfile.ZipFile(f)
    entries = [i for i in z.infolist()
               if i.filename.endswith(".json.gz") and not i.filename.startswith("__MACOSX")]
    entries.sort(key=lambda x: x.filename)
    log.info("entradas=%d total_bytes=%d", len(entries), sum(e.compress_size for e in entries))

    if args.shards == "all":
        chosen = list(range(len(entries)))
    elif "-" in args.shards:
        a, b = args.shards.split("-")
        chosen = list(range(int(a), int(b) + 1))
    else:
        chosen = [int(x) for x in args.shards.split(",")]

    sha = "figshare-43350447"
    uploader = BatchUploader(args.repo, "parts/mp_dump")
    total_rows = 0

    # os.cpu_count() devolve os cores do HOST (64), nao a cota do container
    # (8 no cpu-upgrade): dimensionar por ele cria 63 workers disputando 8
    # cores. cpu_quota le a cota real do cgroup e reserva 1 core para o pai.
    workers = _worker_count(args.workers)
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers)
        log.info("paralelizando com %d workers (cota=%d vCPU, host=%d)",
                 workers, _available_cpus(), os.cpu_count() or 0)

    for n, idx in enumerate(chosen):
        e = entries[idx]
        log.info("[%d/%d] %s comp=%d", n + 1, len(chosen), e.filename, e.compress_size)
        try:
            raw = z.read(e)
        except Exception as ex:
            log.error("leitura falhou %s: %s", e.filename, str(ex)[:150])
            continue
        df = parse_entry(raw, "mp_dump", "v2022.10.28", sha, pool=pool, workers=workers)
        del raw
        if df.empty:
            log.warning("entrada vazia %s", e.filename)
            continue
        df = finalize(df, "mp_dump", "v2022.10.28", sha)
        total_rows += len(df)
        uploader.add(df, "mp_dump-part-" + format(idx, "04d") + ".parquet")
        log.info("progresso linhas=%d elapsed=%.0fs", total_rows, time.monotonic() - t0)

    if pool is not None:
        pool.shutdown(wait=True)
    uploader.flush()
    log.info("concluido linhas=%d commits=%d em %.0fs",
             total_rows, uploader.commits, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
