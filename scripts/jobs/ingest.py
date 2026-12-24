#!/usr/bin/env python3
"""Ingestao das fontes reais para o dataset canonico no Hugging Face Hub.

Duas etapas, separadas de proposito:

  ingest --source <nome>   le UMA fonte (local ou streaming do Hub), normaliza
                           para o esquema canonico e grava uma parte Parquet
                           em parts/<fonte>/part-000.parquet no repo do Hub.
  consolidate              le todas as partes, aplica dedupe, rotulo, familia,
                           propriedades, splits e gate, e publica
                           canonical.parquet + card + audit no Hub.

Cada etapa e idempotente: a parte so e regravada se a fonte mudou, e o
consolidate sempre reconstroi a partir das partes.

Log JSON Lines em logs/ingest-<utc>.jsonl com heartbeat por etapa.

Uso:
    uv run --with pandas --with pyarrow --with pymatgen --with huggingface_hub \
        python scripts/ingest.py ingest --source supercon
    uv run ... python scripts/ingest.py consolidate
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/jobs/ingest.py -> a raiz do repo e parents[2] (parents[1] e scripts/).
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
STAGE = ROOT / "data" / "hub"
LOG_DIR = ROOT / "logs"
REPO = "Lumazini-Code/delta-supercon"

_LOG_PATH = None
_T0 = time.monotonic()


class _Jsonl(logging.Formatter):
    def format(self, record):
        p = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "module": record.name,
            "msg": record.getMessage(),
            "elapsed_s": round(time.monotonic() - _T0, 3),
        }
        extra = getattr(record, "ctx", None)
        if extra:
            p.update(extra)
        if record.exc_info:
            p["exc"] = self.formatException(record.exc_info)
        return json.dumps(p, ensure_ascii=False, default=str)


class _Err(logging.Formatter):
    def format(self, record):
        return "[" + record.levelname[0] + "] " + record.getMessage()


def setup_logging(verbose=False):
    global _LOG_PATH
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _LOG_PATH = LOG_DIR / ("ingest-" + stamp + ".jsonl")
    root = logging.getLogger("ingest")
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    fh = logging.FileHandler(_LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_Jsonl())
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(_Err())
    root.addHandler(sh)


log = logging.getLogger("ingest")


def ctx(**kw):
    return {"ctx": kw}


class Heartbeat:
    def __init__(self, stage, every_s=20.0):
        self.stage = stage
        self.every_s = every_s
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._start = time.monotonic()

    def _run(self):
        while not self._stop.wait(self.every_s):
            log.info("heartbeat %s", self.stage,
                     extra=ctx(stage=self.stage, alive_s=round(time.monotonic() - self._start, 1)))

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


@dataclass
class Stage:
    name: str
    t0: float = field(default_factory=time.monotonic)

    def __enter__(self):
        log.info("etapa iniciada: %s", self.name, extra=ctx(stage=self.name))
        return self

    def __exit__(self, *exc):
        log.info("etapa concluida: %s", self.name,
                 extra=ctx(stage=self.name, duration_s=round(time.monotonic() - self.t0, 2)))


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
    "spacegroup", "structure_cif", "has_cif", "family", "label_state", "Tc_K", "Tc_std",
    "n_measurements", "Tc_censoring_L", "pressure_GPa", "pressure_state",
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "missingness_mask", "quality_tier", "tc_flags", "n_structures", "split",
    "family_holdout", "also_in", "formation_energy", "bulk_modulus",
    "shear_modulus", "eps_static", "magmom", "phonon_freq", "prop_sources",
]

SC_CLASS_MAP = {
    "Cuprate": "cuprate", "Ferrite": "ferrite", "Heavy_fermion": "heavy_fermion",
    "Heavy_fermionChevrel": "heavy_fermion", "OxideHeavy_fermion": "heavy_fermion",
    "Chevrel": "chevrel", "Carbon": "carbon", "Oxide": "oxide", "Other": "other",
}

HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[xX](?![a-z])")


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
    # Hidreto: H sem C e sem O (LuH, LaH10, H3S). Sem esta regra caem em
    # "other" e o split por familia nao consegue esconde-los; O fica de fora
    # porque hidroxido/agua nao e hidreto.
    if "H" in elems and "C" not in elems and "O" not in elems:
        return "hydride"
    if "O" in elems:
        return "oxide"
    return "other"


def empty_frame(n):
    df = pd.DataFrame(index=range(n))
    numeric = NUMERIC_PROPS | {
        "Tc_K", "Tc_std", "Tc_censoring_L", "pressure_GPa", "n_measurements",
        "n_structures", "missingness_mask",
    }
    for c in CANONICAL_COLUMNS:
        df[c] = np.nan if c in numeric else ""
    df["family_holdout"] = False
    return df


def finalize_part(df, source, version, sha):
    df = df.copy()
    df["source"] = source
    df["source_version"] = version
    df["source_hash"] = sha
    df["formula_reduced"] = df["formula_reduced"].astype(str)
    df = df[df["formula_reduced"].str.len() > 0].copy()
    df = df[df["formula_reduced"] != "nan"].copy()

    hint = df["family"].astype(str)
    df["family"] = np.where(
        hint.isin(set(SC_CLASS_MAP.values())), hint, df["formula_reduced"].map(infer_family)
    )

    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
    df["Tc_K"] = tc
    df["Tc_censoring_L"] = L
    df["label_state"] = np.where(
        tc.notna() & (tc > 0), "superconductor",
        np.where(L.notna() & (L > 0), "confirmed_non_sc", "unidentified"),
    )
    df["n_measurements"] = df["n_measurements"].fillna(0).astype(int)
    df["Tc_std"] = pd.to_numeric(df["Tc_std"], errors="coerce").fillna(0.0)

    p = pd.to_numeric(df["pressure_GPa"], errors="coerce")
    df["pressure_GPa"] = p
    df["pressure_state"] = np.where(
        p.notna() & (p > 0), "measured",
        np.where(df["label_state"] == "superconductor", "ambient", "absent"),
    )

    has_struct = df["structure_cif"].astype(str).str.len() > 0
    # has_cif existe para que a consolidacao decida a linha vencedora sem
    # decodificar o blob do CIF: ele e ~78% dos bytes de cada parte e so serve
    # como booleano na passada 1.
    df["has_cif"] = has_struct.astype(bool)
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
        n = sum(1 for p_ in ("band_gap", "e_above_hull", "debye_T", "formation_energy", "bulk_modulus")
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


def src_supercon():
    path = RAW / "supercon" / "20240322_MDR_OAndM.txt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_csv(path, sep="\t", low_memory=False, skiprows=[1])
    log.info("supercon lido", extra=ctx(rows=len(df)))

    out = empty_frame(len(df))
    out["formula_reduced"] = df["chemical formula"].map(reduce_formula)
    out["spacegroup"] = df["space group"].astype("string").fillna("")

    def to_k(s, unit):
        v = pd.to_numeric(s, errors="coerce")
        u = unit.astype(str).str.strip().str.lower()
        return pd.Series(np.where(u.str.startswith("mk"), v / 1000.0, v), index=s.index)

    tc = pd.Series(np.nan, index=df.index)
    for c in ["Tc (of this sample) recommended", "transition temperature (R = 0)",
              "transition temperature (mid point)"]:
        cand = to_k(df[c], df["unit of Tc"])
        tc = tc.where(tc.notna(), cand)
    out["Tc_K"] = tc
    out["Tc_censoring_L"] = pd.to_numeric(
        df["lowest temperature for measurement (not superconducting)"], errors="coerce")
    out["pressure_GPa"] = pd.to_numeric(df["maximum pressure applied"], errors="coerce")
    return finalize_part(out, "supercon_mdr", "2024-03-22", sha)


def src_3dsc():
    tar_path = RAW / "3dsc" / "3DSC_MP.tar.gz"
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
        csv_m = next(m for m in members if m.name.endswith("3DSC_MP.csv"))
        raw = tf.extractfile(csv_m).read().decode("utf-8", "replace")
        cif_index = {}
        for m in members:
            if m.name.endswith(".cif"):
                cif_index[Path(m.name).name] = tf.extractfile(m).read().decode("utf-8", "replace")
    log.info("3dsc lido", extra=ctx(cifs=len(cif_index)))

    lines = [l for l in raw.splitlines() if not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), low_memory=False)

    out = empty_frame(len(df))
    out["formula_reduced"] = df["formula_sc"].map(reduce_formula)
    out["spacegroup"] = df["spacegroup_2"].astype("string").fillna("")
    out["Tc_K"] = pd.to_numeric(df["tc"], errors="coerce")
    out["family"] = df["sc_class"].map(SC_CLASS_MAP).fillna("")
    out["e_above_hull"] = pd.to_numeric(df["e_above_hull_2"], errors="coerce")
    out["band_gap"] = pd.to_numeric(df["band_gap_2"], errors="coerce")
    out["structure_cif"] = [cif_index.get(Path(str(r)).name, "") for r in df["cif"]]
    return finalize_part(out, "3dsc_mp", "2023-06", sha)


def src_foundry():
    path = RAW / "hf" / "foundry_superconductivity.parquet"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_parquet(path)
    out = empty_frame(len(df))
    out["formula_reduced"] = df["name"].map(reduce_formula)
    out["Tc_K"] = pd.to_numeric(df["Tc"], errors="coerce")
    return finalize_part(out, "foundry_superconductivity", "stanev-2018", sha)


# 1 cm^-1 em kelvin (h c / k_B).
CM1_TO_K = 1.438776877


def omega_log_from_modes(modes):
    """omega_log (K) a partir das frequencias de fonon do JARVIS (cm^-1).

    omega_log = exp(mean(ln w)) sobre os modos positivos. O JARVIS traz os
    modos so no ponto Gamma, entao o valor sai enviesado para cima (o omega_log
    real e a media sobre a zona de Brillouin): e PROXY, nao valor DFPT.
    Modos negativos (instabilidade dinamica) sao descartados; sem nenhum modo
    positivo devolve None.
    """
    if not isinstance(modes, list):
        return None
    w = [v for v in modes if isinstance(v, (int, float)) and v > 0]
    if not w:
        return None
    return float(np.exp(np.mean(np.log(w))) * CM1_TO_K)


def src_jarvis():
    path = RAW / "jarvis" / "jdft_3d-9-24-2025.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    log.info("jarvis lido", extra=ctx(records=len(data)))

    from pymatgen.core import Lattice, Structure

    rows = []
    n_wlog = 0
    with Heartbeat("jarvis: estrutura"):
        for rec in data:
            red = reduce_formula(rec.get("formula"))
            if not red:
                continue
            cif = ""
            atoms = rec.get("atoms") or {}
            try:
                lat = Lattice(atoms["lattice_mat"])
                st = Structure(lat, atoms["elements"], atoms["coords"],
                               coords_are_cartesian=True)
                cif = st.to(fmt="cif")
            except Exception:
                cif = ""
            wlog = omega_log_from_modes(rec.get("modes"))
            if wlog is not None:
                n_wlog += 1
            rows.append({
                "formula_reduced": red,
                "spacegroup": str(rec.get("spg_number") or ""),
                "structure_cif": cif,
                "band_gap": rec.get("optb88vdw_bandgap"),
                "e_above_hull": rec.get("ehull"),
                "formation_energy": rec.get("formation_energy_peratom"),
                "bulk_modulus": rec.get("bulk_modulus_kv"),
                "shear_modulus": rec.get("shear_modulus_gv"),
                "eps_static": rec.get("epsx"),
                "magmom": rec.get("magmom_outcar"),
                "omega_log": wlog,
            })
    log.info("jarvis omega_log de modes", extra=ctx(rows=len(rows), com_omega_log=n_wlog))
    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "jarvis_dft", "jdft_3d-9-24-2025", sha)


def src_aflow():
    path = RAW / "hf" / "aflow_debye.parquet"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_parquet(path)
    out = empty_frame(len(df))
    out["formula_reduced"] = df["formula"].map(reduce_formula)
    out["debye_T"] = pd.to_numeric(df["target"], errors="coerce")
    return finalize_part(out, "aflow_debye", "aflow-2024", sha)


def src_matbench_phonons():
    parts = [RAW / "hf" / "matbench_phonons_train.parquet",
             RAW / "hf" / "matbench_phonons_test.parquet"]
    sha = hashlib.sha256(b"".join(p.read_bytes() for p in parts)).hexdigest()
    from pymatgen.core import Lattice, Structure

    def as_matrix(v):
        # o parquet guarda cell/positions como array de objeto aninhado
        # (cell: (1,3,3), positions: (natoms,3) de arrays de objeto). np.asarray
        # direto falha com "setting an array element with a sequence", entao
        # converte recursivamente para listas antes de montar o array.
        def to_list(x):
            if isinstance(x, np.ndarray):
                return [to_list(i) for i in x]
            if isinstance(x, (list, tuple)):
                return [to_list(i) for i in x]
            return float(x)

        a = np.asarray(to_list(v), dtype=float)
        while a.ndim > 2 and a.shape[0] == 1:
            a = a[0]
        return a

    rows = []
    skipped = 0
    for p in parts:
        df = pd.read_parquet(p)
        for _, r in df.iterrows():
            try:
                cell = as_matrix(r["cell"])
                pos = as_matrix(r["positions"])
                z = np.asarray(r["atomic_numbers"], dtype=int).ravel()
                if cell.shape != (3, 3) or pos.shape != (len(z), 3):
                    skipped += 1
                    continue
                st = Structure(Lattice(cell), z.tolist(), pos.tolist(),
                               coords_are_cartesian=True)
                cif = st.to(fmt="cif")
                red = st.composition.reduced_formula
            except Exception:
                skipped += 1
                continue
            rows.append({"formula_reduced": red, "structure_cif": cif,
                         "phonon_freq": float(r["y"])})
    log.info("matbench phonons parseados", extra=ctx(rows=len(rows), skipped=skipped))
    df = pd.DataFrame(rows)
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "matbench_phonons", "matbench-v0.1", sha)


def _h5_to_frame(path, id_col):
    import h5py
    from pymatgen.core import Lattice, Structure

    with h5py.File(path, "r") as f:
        cell = f["data/cell"][:]
        pos = f["data/pos"][:]
        z = f["data/z"][:]
        hull = f["data/energy_above_hull"][:]
        epa = f["data/energy_pa"][:]
        idx = f["indexing/num_atoms"][:]
        ids = f["data/" + id_col][:]

    rows = []
    n = len(idx) - 1
    with Heartbeat("hdf5: estrutura"):
        for i in range(n):
            a, b = int(idx[i]), int(idx[i + 1])
            try:
                st = Structure(Lattice(cell[i]), z[a:b].tolist(), pos[a:b].tolist(),
                               coords_are_cartesian=True)
                cif = st.to(fmt="cif")
                red = st.composition.reduced_formula
            except Exception:
                continue
            rows.append({
                "formula_reduced": red,
                "structure_cif": cif,
                "e_above_hull": float(hull[i]),
                "formation_energy": float(epa[i]),
                "source_id": str(ids[i]),
            })
    return pd.DataFrame(rows)


def src_mp_toolkit():
    tar_path = RAW / "hf" / "mp_toolkits.tar.gz"
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    work = STAGE / "_tmp_mp"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(work)
    df = _h5_to_frame(work / "data.hdf5", "material_id")
    log.info("mp toolkit lido", extra=ctx(rows=len(df)))
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    return finalize_part(out, "mp_toolkit", "mp-toolkits", sha)


def src_oqmd_toolkit():
    tar_path = RAW / "hf" / "oqmd_toolkits.tar.gz"
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    work = STAGE / "_tmp_oqmd"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(work)
    df = _h5_to_frame(work / "data.hdf5", "entry_id")
    log.info("oqmd toolkit lido", extra=ctx(rows=len(df)))
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    return finalize_part(out, "oqmd_toolkit", "oqmd-toolkits", sha)


def src_alexandria(shards=None):
    from huggingface_hub import hf_hub_download
    from pymatgen.core import Structure

    total = 30 if shards is None else min(shards, 30)
    frames = []
    with Heartbeat("alexandria: shards"):
        for i in range(total):
            fn = "data/train-" + format(i, "05d") + "-of-00030.parquet"
            try:
                p = hf_hub_download("atom-int-team/alexandria", fn, repo_type="dataset")
            except Exception as e:
                log.error("shard falhou", extra=ctx(shard=i, err=str(e)[:120]))
                continue
            df = pd.read_parquet(p, columns=["formula", "e_above_hull", "band_gap", "structure"])
            rows = []
            for _, r in df.iterrows():
                red = reduce_formula(r["formula"])
                if not red:
                    continue
                cif = ""
                try:
                    st = Structure.from_dict(json.loads(r["structure"]))
                    cif = st.to(fmt="cif")
                except Exception:
                    cif = ""
                rows.append({"formula_reduced": red, "structure_cif": cif,
                             "e_above_hull": r["e_above_hull"], "band_gap": r["band_gap"]})
            frames.append(pd.DataFrame(rows))
            log.info("shard lido", extra=ctx(shard=i, rows=len(rows)))
            Path(p).unlink(missing_ok=True)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "alexandria", "sAlex-30shards", "streaming")


SOURCES = {
    "supercon": src_supercon,
    "3dsc": src_3dsc,
    "foundry": src_foundry,
    "jarvis": src_jarvis,
    "aflow": src_aflow,
    "matbench_phonons": src_matbench_phonons,
    "mp_toolkit": src_mp_toolkit,
    "oqmd_toolkit": src_oqmd_toolkit,
    "alexandria": src_alexandria,
}


CHUNK_ROWS = 20000


def upload_part(df, source):
    """Grava e envia a parte em pedacos de CHUNK_ROWS linhas.

    Um arquivo unico de dezenas de MB trava o upload (a conexao estagna sem
    erro); pedacos pequenos retomam e falham isoladamente.
    """
    from huggingface_hub import HfApi

    out_dir = STAGE / "parts" / source
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()

    api = HfApi()
    n = len(df)
    chunks = [df.iloc[i:i + CHUNK_ROWS] for i in range(0, n, CHUNK_ROWS)]
    log.info("parte dividida", extra=ctx(source=source, rows=n, chunks=len(chunks)))

    # Partes antigas no Hub que nao serao regravadas (ex.: o part-000 unico de
    # antes do fatiamento): sem isso o merge le as duas versoes e duplica a
    # fonte. Apaga so o que sobra depois de enviar os pedacos novos.
    new_names = {"part-" + format(i, "04d") + ".parquet"
                 for i in range(len(chunks))}
    old_remote = [f for f in api.list_repo_files(REPO, repo_type="dataset")
                  if f.startswith("parts/" + source + "/")
                  and f.split("/")[-1] not in new_names]

    for i, chunk in enumerate(chunks):
        p = out_dir / ("part-" + format(i, "04d") + ".parquet")
        chunk.to_parquet(p, index=False, compression="zstd")
        size = p.stat().st_size
        path_in_repo = "parts/" + source + "/" + p.name
        for attempt in range(1, 4):
            try:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=path_in_repo,
                    repo_id=REPO,
                    repo_type="dataset",
                    commit_message="ingest " + source + " " + p.name + " (" + str(len(chunk)) + " linhas)",
                )
                log.info("pedaco enviado", extra=ctx(source=source, chunk=i, rows=len(chunk), bytes=size))
                break
            except Exception as e:
                log.warning("upload falhou, retry", extra=ctx(source=source, chunk=i, attempt=attempt, err=str(e)[:160]))
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
    if old_remote:
        from huggingface_hub import CommitOperationDelete

        api.create_commit(
            repo_id=REPO, repo_type="dataset",
            operations=[CommitOperationDelete(path_in_repo=f) for f in old_remote],
            commit_message="ingest " + source + ": remove " + str(len(old_remote))
                           + " parte(s) antiga(s)")
        log.info("partes antigas removidas do Hub",
                 extra=ctx(source=source, n=len(old_remote), files=old_remote))
    log.info("parte enviada ao Hub", extra=ctx(source=source, chunks=len(chunks)))
    return out_dir


def consolidate(holdout_family="heavy_fermion", seed=42):
    from huggingface_hub import snapshot_download

    with Stage("download das partes"):
        local = snapshot_download(REPO, repo_type="dataset",
                                  allow_patterns="parts/*/*.parquet")
    parts = sorted(Path(local).glob("parts/*/*.parquet"))
    log.info("partes encontradas", extra=ctx(n=len(parts)))
    frames = []
    for p in parts:
        d = pd.read_parquet(p)
        log.info("parte lida", extra=ctx(name=p.parent.name, rows=len(d)))
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    log.info("concatenado", extra=ctx(rows=len(df), sources=df["source"].value_counts().to_dict()))

    with Stage("dedupe por formula"):
        df["_score"] = (
            df["structure_cif"].astype(str).str.len().gt(0).astype(int) * 4
            + df[["band_gap", "e_above_hull", "debye_T", "formation_energy"]].notna().sum(axis=1)
        )
        df = df.sort_values("_score", ascending=False)
        agg = df.groupby("formula_reduced").agg(
            Tc_mean=("Tc_K", "mean"), Tc_std=("Tc_K", "std"),
            n_meas=("Tc_K", "count"), L_max=("Tc_censoring_L", "max"),
        )
        first = df.drop_duplicates("formula_reduced", keep="first").set_index("formula_reduced")
        others = df.groupby("formula_reduced")["source"].agg(lambda s: ",".join(sorted(set(s))))
        first["also_in"] = others
        first["Tc_K"] = agg["Tc_mean"]
        first["Tc_std"] = agg["Tc_std"].fillna(0.0)
        first["n_measurements"] = agg["n_meas"].fillna(0).astype(int)
        first["Tc_censoring_L"] = agg["L_max"]
        df = first.reset_index()
        log.info("dedupe concluido", extra=ctx(rows=len(df)))

    with Stage("rotulos"):
        tc = pd.to_numeric(df["Tc_K"], errors="coerce")
        L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
        df["Tc_K"] = tc
        df["label_state"] = np.where(
            tc.notna() & (tc > 0), "superconductor",
            np.where(L.notna() & (L > 0), "confirmed_non_sc", "unidentified"))
        has_h = df["formula_reduced"].map(lambda f: "H" in formula_elements(str(f)))
        press = pd.to_numeric(df["pressure_GPa"], errors="coerce").fillna(0) > 0
        bad = (tc > 150) & ~has_h & ~press
        if bad.any():
            log.warning("Tc implausivel removido", extra=ctx(rows=int(bad.sum())))
            df.loc[bad, "tc_flags"] = "tc_implausivel"
            df.loc[bad, "Tc_K"] = np.nan
            df.loc[bad, "label_state"] = "unidentified"
        log.info("rotulos", extra=ctx(counts=df["label_state"].value_counts().to_dict()))

    with Stage("splits"):
        rng = np.random.default_rng(seed)
        df["split"] = "train"
        df["family_holdout"] = False
        for fam, g in df.groupby("family", sort=False):
            idx = g.index.to_numpy().copy()
            rng.shuffle(idx)
            n = len(idx)
            if fam == holdout_family and n >= 20:
                df.loc[idx, "split"] = "test"
                df.loc[idx, "family_holdout"] = True
                continue
            n_test = max(1, int(round(n * 0.10))) if n >= 10 else 0
            n_val = max(1, int(round(n * 0.10))) if n >= 10 else 0
            df.loc[idx[:n_test], "split"] = "test"
            df.loc[idx[n_test:n_test + n_val], "split"] = "val"
        log.info("splits", extra=ctx(counts=df["split"].value_counts().to_dict()))

    with Stage("gate"):
        gate = {}
        gate["formula_duplicada"] = {"value": int(df["formula_reduced"].duplicated().sum())}
        gate["formula_duplicada"]["ok"] = gate["formula_duplicada"]["value"] == 0
        multi = df.groupby("material_id")["split"].nunique()
        gate["material_em_dois_splits"] = {"value": int((multi > 1).sum()),
                                           "ok": bool((multi <= 1).all())}
        hold = set(df.loc[df["family_holdout"], "family"])
        train_f = set(df.loc[df["split"] == "train", "family"])
        gate["familia_holdout_no_treino"] = {"value": sorted(hold & train_f),
                                             "ok": not (hold & train_f)}
        leak = [c for c in df.columns if re.search(r"(?i)hc1|hc2|meissner|energy_gap|specific_heat", c)]
        gate["colunas_de_vazamento"] = {"value": leak, "ok": not leak}
        gate["tc_por_split"] = df.groupby("split")["Tc_K"].agg(
            ["count", "mean", "median", "std"]).round(3).to_dict(orient="index")
        failed = [k for k, v in gate.items() if isinstance(v, dict) and v.get("ok") is False]
        log.info("gate", extra=ctx(failed=failed))

    with Stage("escrita"):
        out_dir = STAGE / "final"
        out_dir.mkdir(parents=True, exist_ok=True)
        keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
        df = df[keep]
        pq = out_dir / "canonical.parquet"
        df.to_parquet(pq, index=False, compression="zstd")
        log.info("parquet", extra=ctx(rows=len(df), bytes=pq.stat().st_size))

        audit = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(df)),
            "sources": df["source"].value_counts().to_dict(),
            "counts": {
                "family": df["family"].value_counts().to_dict(),
                "label_state": df["label_state"].value_counts().to_dict(),
                "split": df["split"].value_counts().to_dict(),
                "quality_tier": df["quality_tier"].value_counts().to_dict(),
            },
            "missing_rate": {p: round(float(df[p].isna().mean()), 4) for p in PROPERTIES},
            "tc_stats": {
                "count": int(df["Tc_K"].notna().sum()),
                "mean": round(float(df["Tc_K"].mean()), 3) if df["Tc_K"].notna().any() else None,
                "max": round(float(df["Tc_K"].max()), 3) if df["Tc_K"].notna().any() else None,
            },
            "gate": gate,
        }
        (out_dir / "audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False, default=str))

        sample = df.head(200).drop(columns=["structure_cif"], errors="ignore")
        sample.to_json(out_dir / "sample.jsonl", orient="records", lines=True, force_ascii=False)

        card = build_card(df, audit)
        (out_dir / "README.md").write_text(card, encoding="utf-8")

        from huggingface_hub import HfApi
        api = HfApi()
        for f in ["canonical.parquet", "audit.json", "sample.jsonl", "README.md"]:
            api.upload_file(path_or_fileobj=str(out_dir / f), path_in_repo=f,
                            repo_id=REPO, repo_type="dataset",
                            commit_message="consolidate: " + f)
            log.info("enviado", extra=ctx(file=f))
    return audit


def build_card(df, audit):
    L = [
        "# Delta-SuperCon - dataset canonico",
        "",
        "Gerado por scripts/ingest.py consolidate em " + audit["generated_at"] + ".",
        "",
        "## Fontes",
        "",
        "| fonte | linhas |",
        "|---|---|",
    ]
    for k, v in audit["sources"].items():
        L.append("| " + k + " | " + str(v) + " |")
    L += ["", "## Contagens", "", "- linhas: " + str(audit["rows"]), ""]
    for k, v in audit["counts"].items():
        L += ["### " + k, ""]
        for kk, vv in v.items():
            L.append("- " + str(kk) + ": " + str(vv))
        L.append("")
    L += ["## Taxa de ausencia", "", "| propriedade | ausente |", "|---|---|"]
    for p, r in audit["missing_rate"].items():
        L.append("| " + p + " | " + format(r, ".1%") + " |")
    L += ["", "## Gate", "", json.dumps(audit["gate"], indent=2, ensure_ascii=False, default=str)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--source", required=True, choices=sorted(SOURCES))
    p_ing.add_argument("--shards", type=int, default=None)

    p_con = sub.add_parser("consolidate")
    p_con.add_argument("--holdout-family", default="heavy_fermion")
    p_con.add_argument("--seed", type=int, default=42)

    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    setup_logging(args.verbose)

    log.info("inicio", extra=ctx(cmd=args.cmd, repo=REPO))

    if args.cmd == "ingest":
        fn = SOURCES[args.source]
        with Stage("ingest " + args.source), Heartbeat("ingest " + args.source):
            df = fn(args.shards) if args.source == "alexandria" else fn()
        if df.empty:
            log.error("fonte vazia", extra=ctx(source=args.source))
            return 1
        upload_part(df, args.source)
        log.info("ingest concluido", extra=ctx(source=args.source, rows=len(df)))
        print("ok: " + args.source + " -> " + str(len(df)) + " linhas", file=sys.stderr)
        return 0

    audit = consolidate(args.holdout_family, args.seed)
    log.info("consolidate concluido", extra=ctx(rows=audit["rows"], log=str(_LOG_PATH)))
    print("ok: " + str(audit["rows"]) + " linhas no dataset canonico", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
