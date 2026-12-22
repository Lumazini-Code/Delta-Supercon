#!/usr/bin/env python3
"""Monta o dataset canonico do Delta-SuperCon a partir das fontes locais.

Implementa o pipeline do DATASETS.md 5.5 na ordem: ingestao (hash + versao),
normalizacao (formula reduzida, Tc em K, pressao em GPa), dedupe por identidade
de material, resolucao de rotulo (regra de Tc, censura L, label_state),
atribuicao de familia, join de propriedades com proveniencia, auditoria de
ausencia, splits estratificados por familia e congelamento (Parquet + JSONL +
card + audit).

O log e JSON Lines em logs/build_dataset-<utc>.jsonl, com heartbeat periodico:
se o heartbeat parar, o processo travou.

Uso:
    uv run --with pandas --with pyarrow --with pymatgen python scripts/build_dataset.py
    uv run ... python scripts/build_dataset.py --max-supercon 3000 --no-jarvis
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import shutil
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_DEFAULT = ROOT / "data" / "processed"
LOG_DIR = ROOT / "logs"

# --------------------------------------------------------------------------
# Logging estruturado (JSON Lines + resumo no stderr)
# --------------------------------------------------------------------------

_LOG_PATH = None
_T0 = time.monotonic()


class _JsonlFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "module": record.name,
            "msg": record.getMessage(),
            "elapsed_s": round(time.monotonic() - _T0, 3),
        }
        extra = getattr(record, "ctx", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class _StderrFormatter(logging.Formatter):
    def format(self, record):
        return "[" + record.levelname[0] + "] " + record.getMessage()


def setup_logging(verbose=False):
    global _LOG_PATH
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _LOG_PATH = LOG_DIR / ("build_dataset-" + stamp + ".jsonl")

    root = logging.getLogger("build")
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    fh = logging.FileHandler(_LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(_JsonlFormatter())
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(_StderrFormatter())
    root.addHandler(sh)
    return root


log = logging.getLogger("build")


def ctx(**kw):
    return {"ctx": kw}


class Heartbeat:
    """Emite INFO periodico enquanto uma etapa longa roda."""

    def __init__(self, stage, every_s=15.0):
        self.stage = stage
        self.every_s = every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._start = time.monotonic()

    def _run(self):
        while not self._stop.wait(self.every_s):
            log.info(
                "heartbeat %s ainda em execucao",
                self.stage,
                extra=ctx(stage=self.stage, alive_s=round(time.monotonic() - self._start, 1)),
            )

    def __enter__(self):
        self._thread.start()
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
        log.info(
            "etapa concluida: %s",
            self.name,
            extra=ctx(stage=self.name, duration_s=round(time.monotonic() - self.t0, 2)),
        )


# --------------------------------------------------------------------------
# Proveniencia
# --------------------------------------------------------------------------


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class SourceInfo:
    name: str
    version: str
    path: str
    sha256: str
    rows: int = 0


SOURCES = {}


def register_source(name, version, path):
    if not path.exists():
        raise FileNotFoundError("fonte ausente: " + str(path))
    digest = sha256_file(path)
    info = SourceInfo(name=name, version=version, path=str(path.relative_to(ROOT)), sha256=digest)
    SOURCES[name] = info
    log.info(
        "fonte registrada: %s",
        name,
        extra=ctx(source=name, version=version, sha256=digest[:16], bytes=path.stat().st_size),
    )
    return info


# --------------------------------------------------------------------------
# Normalizacao de formula
# --------------------------------------------------------------------------

_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
# X e placeholder de dopante desconhecido ("X1Ba0.6Y0.4Cu1O1"), nao elemento.
# O X pode vir seguido de digito, entao a checagem nao pode exigir fim de token.
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[xX](?![a-z])")


def reduce_formula(formula):
    """Formula reduzida via pymatgen; None quando a formula nao e parseavel."""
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
        # pymatgen aceita X como elemento dummy; a formula nao identifica o
        # material, entao nao serve como chave de dedupe nem como feature.
        if "X" in {str(e.symbol) for e in comp.elements}:
            return None
        return comp.reduced_formula
    except Exception:
        return None


def formula_elements(reduced):
    return {m.group(1) for m in _ELEM_RE.finditer(reduced)}


# --------------------------------------------------------------------------
# Familia (regra por estrutura/composicao; sc_class tem precedencia)
# --------------------------------------------------------------------------

SC_CLASS_MAP = {
    "Cuprate": "cuprate",
    "Ferrite": "ferrite",
    "Heavy_fermion": "heavy_fermion",
    "Heavy_fermionChevrel": "heavy_fermion",
    "OxideHeavy_fermion": "heavy_fermion",
    "Chevrel": "chevrel",
    "Carbon": "carbon",
    "Oxide": "oxide",
    "Other": "other",
}

HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}


def infer_family(reduced):
    """Regra por composicao, usada quando a fonte nao traz sc_class."""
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


# --------------------------------------------------------------------------
# Esquema canonico
# --------------------------------------------------------------------------

PROPERTIES = [
    "DOS_EF",
    "lambda",
    "omega_log",
    "debye_T",
    "e_above_hull",
    "band_gap",
    "formation_energy",
    "bulk_modulus",
    "shear_modulus",
    "eps_static",
    "magmom",
    "phonon_freq",
    "spacegroup",
    "structure_cif",
]

CANONICAL_COLUMNS = [
    "material_id",
    "source",
    "source_version",
    "source_hash",
    "formula_reduced",
    "spacegroup",
    "structure_cif",
    "family",
    "label_state",
    "Tc_K",
    "Tc_std",
    "n_measurements",
    "Tc_censoring_L",
    "pressure_GPa",
    "pressure_state",
    "DOS_EF",
    "lambda",
    "omega_log",
    "debye_T",
    "e_above_hull",
    "band_gap",
    "missingness_mask",
    "quality_tier",
    "tc_flags",
    "n_structures",
    "split",
    "family_holdout",
    "also_in",
    "formation_energy",
    "bulk_modulus",
    "shear_modulus",
    "eps_static",
    "magmom",
    "phonon_freq",
    "prop_sources",
]


def missingness_mask(row):
    mask = 0
    for i, prop in enumerate(PROPERTIES):
        val = row.get(prop)
        if val is None:
            continue
        if isinstance(val, float) and np.isnan(val):
            continue
        if isinstance(val, str) and not val.strip():
            continue
        mask |= 1 << i
    return mask


def make_material_id(source, formula, spacegroup):
    sg = "" if spacegroup is None else str(spacegroup).strip()
    if sg in ("None", "nan"):
        sg = ""
    key = str(source) + "|" + str(formula) + "|" + sg
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Carregadores
# --------------------------------------------------------------------------


def load_supercon(max_rows):
    """SuperCon MDR: rotulos experimentais. A 2a linha e codigos, nao dados."""
    path = RAW / "supercon" / "20240322_MDR_OAndM.txt"
    register_source("supercon_mdr", "2024-03-22", path)
    with Stage("supercon: leitura"):
        df = pd.read_csv(path, sep="\t", low_memory=False, skiprows=[1])
    log.info("supercon lido", extra=ctx(rows=len(df), cols=len(df.columns)))
    if max_rows:
        df = df.head(max_rows)
        log.warning("supercon truncado por --max-supercon", extra=ctx(rows=len(df)))

    tc_cols = [
        "Tc (of this sample) recommended",
        "transition temperature (R = 0)",
        "transition temperature (mid point)",
    ]
    required = tc_cols + [
        "chemical formula",
        "lowest temperature for measurement (not superconducting)",
        "maximum pressure applied",
        "space group",
        "unit of Tc",
        "publication year of reference",
    ]
    for c in required:
        if c not in df.columns:
            log.error("coluna esperada ausente no supercon", extra=ctx(column=c))
            raise KeyError(c)

    units = df["unit of Tc"].dropna().astype(str).str.strip().value_counts().to_dict()
    log.info("unidades de Tc no supercon", extra=ctx(units=units))

    out = pd.DataFrame()
    out["formula_raw"] = df["chemical formula"]
    out["spacegroup_raw"] = df["space group"]
    out["year"] = pd.to_numeric(df["publication year of reference"], errors="coerce")

    def to_kelvin(series, unit):
        vals = pd.to_numeric(series, errors="coerce")
        u = unit.astype(str).str.strip().str.lower()
        vals = np.where(u.str.startswith("mk"), vals / 1000.0, vals)
        return pd.Series(vals, index=series.index)

    tc = pd.Series(np.nan, index=df.index)
    for c in tc_cols:
        cand = to_kelvin(df[c], df["unit of Tc"])
        tc = tc.where(tc.notna(), cand)
    out["Tc_K"] = tc
    out["Tc_censoring_L"] = pd.to_numeric(
        df["lowest temperature for measurement (not superconducting)"], errors="coerce"
    )
    out["pressure_GPa"] = pd.to_numeric(df["maximum pressure applied"], errors="coerce")
    out["source"] = "supercon_mdr"
    out["source_version"] = "2024-03-22"
    out["source_hash"] = SOURCES["supercon_mdr"].sha256
    out["has_structure"] = False
    out["family_hint"] = None
    out["e_above_hull"] = np.nan
    out["band_gap"] = np.nan
    out["structure_cif"] = None
    out["n_structures"] = 1
    return out


def load_3dsc_mp(cif_dir, max_rows):
    """3DSC_MP: SuperCon casado com estruturas do MP (CIF + Tc + sc_class)."""
    tar_path = RAW / "3dsc" / "3DSC_MP.tar.gz"
    register_source("3dsc_mp", "2023-06", tar_path)

    with Stage("3dsc_mp: extracao do tar"):
        with tarfile.open(tar_path) as tf:
            members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
            csv_member = None
            for m in members:
                if m.name.endswith("3DSC_MP.csv"):
                    csv_member = m
                    break
            if csv_member is None:
                raise FileNotFoundError("3DSC_MP.csv nao encontrado no tar")
            raw = tf.extractfile(csv_member).read().decode("utf-8", "replace")
            if not cif_dir.exists():
                cif_dir.mkdir(parents=True, exist_ok=True)
                for m in members:
                    if m.name.endswith(".cif"):
                        tf.extract(m, path=cif_dir.parent)
                log.info("cifs extraidos", extra=ctx(dir=str(cif_dir)))

    lines = [l for l in raw.splitlines() if not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), low_memory=False)
    log.info("3dsc_mp lido", extra=ctx(rows=len(df), cols=len(df.columns)))
    if max_rows:
        df = df.head(max_rows)

    out = pd.DataFrame()
    out["formula_raw"] = df["formula_sc"]
    out["spacegroup_raw"] = df["spacegroup_2"]
    out["Tc_K"] = pd.to_numeric(df["tc"], errors="coerce")
    out["Tc_censoring_L"] = np.nan
    out["pressure_GPa"] = np.nan
    out["source"] = "3dsc_mp"
    out["source_version"] = "2023-06"
    out["source_hash"] = SOURCES["3dsc_mp"].sha256
    out["has_structure"] = True
    out["family_hint"] = df["sc_class"].map(SC_CLASS_MAP)
    out["e_above_hull"] = pd.to_numeric(df["e_above_hull_2"], errors="coerce")
    out["band_gap"] = pd.to_numeric(df["band_gap_2"], errors="coerce")
    out["year"] = np.nan
    out["n_structures"] = 1

    # A coluna cif traz um caminho do repositorio original (data/final/MP/cifs/...),
    # que nao existe aqui: o CIF e resolvido pelo basename dentro de cif_dir.
    index = {}
    search_root = cif_dir.parent
    for p in search_root.rglob("*.cif"):
        if not p.name.startswith("._"):
            index[p.name] = p
    log.info("indice de cif montado", extra=ctx(files=len(index), dir=str(search_root)))

    cifs = []
    missing = 0
    for rel in df["cif"].astype(str):
        name = Path(rel).name
        p = index.get(name)
        if p is not None:
            cifs.append(p.read_text(encoding="utf-8", errors="replace"))
        else:
            cifs.append(None)
            missing += 1
    if missing:
        log.warning("cif ausente para linhas do 3dsc_mp", extra=ctx(missing=missing, total=len(df)))
    out["structure_cif"] = cifs
    return out


def load_foundry(max_rows):
    """SuperCon limpo (Stanev): formula + Tc, sem estrutura."""
    path = RAW / "hf" / "foundry_superconductivity.parquet"
    register_source("foundry_superconductivity", "stanev-2018", path)
    df = pd.read_parquet(path)
    log.info("foundry lido", extra=ctx(rows=len(df)))
    if max_rows:
        df = df.head(max_rows)
    out = pd.DataFrame()
    out["formula_raw"] = df["name"]
    out["spacegroup_raw"] = None
    out["Tc_K"] = pd.to_numeric(df["Tc"], errors="coerce")
    out["Tc_censoring_L"] = np.nan
    out["pressure_GPa"] = np.nan
    out["source"] = "foundry_superconductivity"
    out["source_version"] = "stanev-2018"
    out["source_hash"] = SOURCES["foundry_superconductivity"].sha256
    out["has_structure"] = False
    out["family_hint"] = None
    out["e_above_hull"] = np.nan
    out["band_gap"] = np.nan
    out["structure_cif"] = None
    out["year"] = np.nan
    out["n_structures"] = 1
    return out


def load_jarvis_properties():
    """JARVIS-DFT 3D: propriedades DFT por formula (Tc_supercon NAO e rotulo)."""
    path = RAW / "jarvis" / "jdft_3d-9-24-2025.json"
    register_source("jarvis_dft", "jdft_3d-9-24-2025", path)
    with Stage("jarvis: leitura do json"), Heartbeat("jarvis"):
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    log.info("jarvis lido", extra=ctx(records=len(data)))

    rows = []
    skipped = 0
    for rec in data:
        formula = rec.get("formula")
        red = reduce_formula(formula) if formula else None
        if not red:
            skipped += 1
            continue
        rows.append(
            {
                "formula_reduced": red,
                "jv_band_gap": rec.get("optb88vdw_bandgap"),
                "jv_e_above_hull": rec.get("ehull"),
                "jv_formation_energy": rec.get("formation_energy_peratom"),
                "jv_bulk_modulus": rec.get("bulk_modulus_kv"),
                "jv_shear_modulus": rec.get("shear_modulus_gv"),
                "jv_eps_static": rec.get("epsx"),
                "jv_magmom": rec.get("magmom_outcar"),
                "jv_spacegroup": rec.get("spg_number"),
                "jv_density": rec.get("density"),
                "jv_nat": rec.get("nat"),
            }
        )
    log.info("jarvis formulas", extra=ctx(parsed=len(rows), skipped=skipped))
    df = pd.DataFrame(rows)
    # O JSON do JARVIS mistura numero e string ("na", "None") nos mesmos campos.
    for col in df.columns:
        if col != "formula_reduced":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["formula_reduced"], keep="first")
    log.info("jarvis propriedades agregadas", extra=ctx(rows=len(df)))
    return df


def load_aflow_debye():
    path = RAW / "hf" / "aflow_debye.parquet"
    register_source("aflow_debye", "aflow-2024", path)
    df = pd.read_parquet(path)
    df["formula_reduced"] = df["formula"].map(reduce_formula)
    df = df.dropna(subset=["formula_reduced"])
    df["debye_T"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.drop_duplicates(subset=["formula_reduced"], keep="first")
    log.info("aflow debye agregado", extra=ctx(rows=len(df)))
    return df[["formula_reduced", "debye_T"]]


def load_mp_summary():
    path = RAW / "mp" / "summary_sample.jsonl"
    register_source("mp_summary_sample", "api-sample-2000", path)
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            formula = rec.get("formula_pretty")
            red = reduce_formula(formula) if formula else None
            if not red:
                continue
            rows.append(
                {
                    "formula_reduced": red,
                    "mp_band_gap": rec.get("band_gap"),
                    "mp_e_above_hull": rec.get("energy_above_hull"),
                    "mp_is_metal": rec.get("is_metal"),
                    "mp_has_phonon": bool(rec.get("phonon_IDs")),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        log.warning("mp summary sample sem formulas parseaveis")
        return pd.DataFrame(
            columns=["formula_reduced", "mp_band_gap", "mp_e_above_hull", "mp_is_metal", "mp_has_phonon"]
        )
    df = df.drop_duplicates(subset=["formula_reduced"], keep="first")
    log.info("mp summary agregado", extra=ctx(rows=len(df)))
    return df


def load_alexandria():
    path = RAW / "hf" / "alexandria_shard0.parquet"
    register_source("alexandria_shard0", "sAlex-shard0", path)
    df = pd.read_parquet(path, columns=["formula", "e_above_hull", "band_gap"])
    df["formula_reduced"] = df["formula"].map(reduce_formula)
    df = df.dropna(subset=["formula_reduced"])
    df = df.groupby("formula_reduced", as_index=False).agg(
        alx_e_above_hull=("e_above_hull", "min"),
        alx_band_gap=("band_gap", "min"),
    )
    log.info("alexandria agregada", extra=ctx(rows=len(df)))
    return df


# --------------------------------------------------------------------------
# Dedupe por identidade de material
# --------------------------------------------------------------------------


def dedupe_structures(df):
    """Agrupa por formula reduzida e usa StructureMatcher dentro do grupo.

    Mantem uma estrutura representativa por material e guarda n_structures.
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True)
    keep_idx = []
    dropped = 0
    parse_fail = 0
    groups = df.groupby("formula_reduced", sort=False)

    with Heartbeat("dedupe_structures"):
        for formula, g in groups:
            if len(g) == 1:
                keep_idx.append(g.index[0])
                continue
            structs = []
            for idx, row in g.iterrows():
                cif = row.get("structure_cif")
                st = None
                if isinstance(cif, str) and cif.strip():
                    try:
                        st = Structure.from_str(cif, fmt="cif")
                    except Exception:
                        st = None
                        parse_fail += 1
                structs.append((idx, st))

            reps = []
            for idx, st in structs:
                if st is None:
                    reps.append((idx, None))
                    continue
                matched = False
                for ridx, rst in reps:
                    if rst is None:
                        continue
                    try:
                        if matcher.fit(st, rst):
                            matched = True
                            break
                    except Exception:
                        continue
                if not matched:
                    reps.append((idx, st))
                else:
                    dropped += 1

            # n_structures conta ESTRUTURAS distintas, nao linhas da fonte:
            # linha sem CIF (SuperCon, Foundry) tem 0 estrutura, nao 1.
            n_struct = sum(1 for _, st in reps if st is not None)
            for ridx, rst in reps:
                keep_idx.append(ridx)
                df.at[ridx, "n_structures"] = n_struct

    out = df.loc[sorted(set(keep_idx))].copy()
    out["n_structures"] = out["n_structures"].fillna(0).astype(int)
    log.info(
        "dedupe estrutural concluido",
        extra=ctx(before=len(df), after=len(out), merged=dropped, cif_parse_fail=parse_fail),
    )
    return out


# --------------------------------------------------------------------------
# Merge entre fontes: uma linha por material
# --------------------------------------------------------------------------

NUMERIC_PROPS = {
    "band_gap",
    "e_above_hull",
    "debye_T",
    "formation_energy",
    "bulk_modulus",
    "shear_modulus",
    "eps_static",
    "magmom",
    "DOS_EF",
    "lambda",
    "omega_log",
    "phonon_freq",
}

PROP_PRIORITY = [
    "structure_cif",
    "band_gap",
    "e_above_hull",
    "debye_T",
    "formation_energy",
    "bulk_modulus",
    "shear_modulus",
    "eps_static",
    "magmom",
    "spacegroup",
]


def _completeness(row):
    score = 0
    for prop in PROP_PRIORITY:
        val = row.get(prop)
        if val is None:
            continue
        if isinstance(val, float) and np.isnan(val):
            continue
        if isinstance(val, str) and not val.strip():
            continue
        score += 1
    return score


def merge_across_sources(df):
    """Uma linha por material: mantem a fonte mais completa e registra as outras.

    MP, OQMD, AFLOW, Alexandria e SuperCon compartilham estruturas do ICSD e
    polimorfos; sem esse merge a mesma formula aparece em varios splits.
    """
    df = df.copy()
    df["also_in"] = ""
    keep = []
    merged = 0
    groups = df.groupby("formula_reduced", sort=False)
    with Heartbeat("merge_across_sources"):
        for formula, g in groups:
            if len(g) == 1:
                keep.append(g.index[0])
                continue
            scores = g.apply(_completeness, axis=1)
            best = scores.idxmax()
            row = g.loc[best].copy()
            others = sorted(set(g.loc[g.index != best, "source"].astype(str)))
            row["also_in"] = ",".join(others)
            row["n_structures"] = int(pd.to_numeric(g["n_structures"], errors="coerce").fillna(0).sum())
            # Tc de outras fontes entra como medicao adicional
            tc_vals = pd.to_numeric(g["Tc_K"], errors="coerce").dropna()
            if len(tc_vals) > 1:
                row["Tc_K"] = float(tc_vals.mean())
                row["Tc_std"] = float(tc_vals.std(ddof=0))
                row["n_measurements"] = int(len(tc_vals))
            # label_state depende de Tc_K, que acabou de mudar: recalcula.
            tc = row.get("Tc_K")
            if pd.notna(tc) and tc > 0:
                row["label_state"] = "superconductor"
            elif pd.notna(row.get("Tc_censoring_L")) and row["Tc_censoring_L"] > 0:
                row["label_state"] = "confirmed_non_sc"
            else:
                row["label_state"] = "unidentified"
            df.loc[best] = row
            keep.append(best)
            merged += 1
    out = df.loc[sorted(set(keep))].copy()
    log.info(
        "merge entre fontes concluido",
        extra=ctx(before=len(df), after=len(out), merged=merged),
    )
    return out


# --------------------------------------------------------------------------
# Resolucao de rotulo
# --------------------------------------------------------------------------


def resolve_labels(df):
    """Regra de Stanev: Tc unica usa; multiplas -> media se std < 5 K, senao exclui."""
    df = df.copy()
    df["Tc_K"] = pd.to_numeric(df["Tc_K"], errors="coerce")
    df["Tc_censoring_L"] = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")

    agg = df.groupby("formula_reduced").agg(
        Tc_mean=("Tc_K", "mean"),
        Tc_std=("Tc_K", "std"),
        n_meas=("Tc_K", "count"),
        L_max=("Tc_censoring_L", "max"),
    )
    agg["Tc_std"] = agg["Tc_std"].fillna(0.0)

    conflict = (agg["n_meas"] > 1) & (agg["Tc_std"] >= 5.0)
    log.info(
        "conflito de Tc entre medicoes",
        extra=ctx(conflicts=int(conflict.sum()), total=len(agg)),
    )

    df = df.merge(agg, left_on="formula_reduced", right_index=True, how="left")
    df = df[~df["formula_reduced"].map(conflict).fillna(False)].copy()

    df["Tc_K"] = df["Tc_mean"]
    df["Tc_std"] = df["Tc_std"]
    df["n_measurements"] = df["n_meas"].fillna(0).astype(int)
    df["Tc_censoring_L"] = df["L_max"]

    def label_state(row):
        tc = row["Tc_K"]
        if pd.notna(tc) and tc > 0:
            return "superconductor"
        if pd.notna(row["Tc_censoring_L"]) and row["Tc_censoring_L"] > 0:
            return "confirmed_non_sc"
        return "unidentified"

    df["label_state"] = df.apply(label_state, axis=1)

    # Plausibilidade de Tc: acima de 150 K so hidretos (H na formula) ou
    # pressao medida sustentam o valor. O SuperCon tem erros de digitacao
    # (ErBa2Cu3O7 a 275 K, PbCO3 a 323 K) que envenenariam o rotulo.
    df["tc_flags"] = ""
    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    has_h = df["formula_reduced"].map(lambda f: "H" in formula_elements(str(f)))
    press = pd.to_numeric(df["pressure_GPa"], errors="coerce").fillna(0) > 0
    implausible = (tc > 150) & ~has_h & ~press
    if implausible.any():
        log.warning(
            "Tc implausivel removido do rotulo",
            extra=ctx(
                rows=int(implausible.sum()),
                examples=df.loc[implausible, "formula_reduced"].head(8).tolist(),
                max_removed=float(tc[implausible].max()),
            ),
        )
        df.loc[implausible, "tc_flags"] = "tc_implausivel"
        df.loc[implausible, "Tc_K"] = np.nan
        df.loc[implausible, "label_state"] = "unidentified"

    log.info("rotulos resolvidos", extra=ctx(counts=df["label_state"].value_counts().to_dict()))
    return df


def resolve_pressure(df):
    df = df.copy()
    p = pd.to_numeric(df["pressure_GPa"], errors="coerce")
    df["pressure_GPa"] = p

    def state(row):
        if pd.notna(row["pressure_GPa"]) and row["pressure_GPa"] > 0:
            return "measured"
        if row["label_state"] == "superconductor":
            return "ambient"
        return "absent"

    df["pressure_state"] = df.apply(state, axis=1)
    log.info("estado de pressao", extra=ctx(counts=df["pressure_state"].value_counts().to_dict()))
    return df


# --------------------------------------------------------------------------
# Join de propriedades
# --------------------------------------------------------------------------


def join_properties(df, use_jarvis):
    df = df.copy()
    df["prop_sources"] = ""

    def merge_prop(base, other, mapping, tag):
        for dst_col in mapping.values():
            if dst_col not in base.columns:
                base[dst_col] = np.nan
        before = int(base[list(mapping.values())].notna().sum().sum())
        # Renomeia a coluna da fonte para o nome canonico ANTES do merge: se a
        # coluna destino ja existe, o suffixes do pandas nao gera "__tag" e o
        # valor nunca chegaria ao destino.
        other = other.rename(columns=mapping)
        base = base.merge(other, on="formula_reduced", how="left", suffixes=("", "__" + tag))
        for dst_col in mapping.values():
            suffixed = dst_col + "__" + tag
            if suffixed in base.columns:
                incoming = base[suffixed]
                # proveniencia por propriedade: so registra a fonte quando ela
                # de fato preencheu um valor que estava vazio.
                filled_now = base[dst_col].isna() & incoming.notna()
                if filled_now.any():
                    cur = base["prop_sources"].fillna("")
                    add = dst_col + ":" + tag
                    base.loc[filled_now, "prop_sources"] = np.where(
                        cur[filled_now].str.len() > 0, cur[filled_now] + ";" + add, add
                    )
                base[dst_col] = base[dst_col].where(base[dst_col].notna(), incoming)
                base = base.drop(columns=[suffixed])
            if dst_col in NUMERIC_PROPS:
                base[dst_col] = pd.to_numeric(base[dst_col], errors="coerce")
        after = int(base[list(mapping.values())].notna().sum().sum())
        log.info("join de propriedades", extra=ctx(source=tag, filled=after - before))
        return base

    with Stage("join: aflow debye"):
        df = merge_prop(df, load_aflow_debye(), {"debye_T": "debye_T"}, "aflow")

    with Stage("join: mp summary"):
        df = merge_prop(
            df,
            load_mp_summary(),
            {"mp_band_gap": "band_gap", "mp_e_above_hull": "e_above_hull"},
            "mp",
        )

    with Stage("join: alexandria"):
        df = merge_prop(
            df,
            load_alexandria(),
            {"alx_band_gap": "band_gap", "alx_e_above_hull": "e_above_hull"},
            "alx",
        )

    if use_jarvis:
        with Stage("join: jarvis dft"):
            df = merge_prop(
                df,
                load_jarvis_properties(),
                {
                    "jv_band_gap": "band_gap",
                    "jv_e_above_hull": "e_above_hull",
                    "jv_formation_energy": "formation_energy",
                    "jv_bulk_modulus": "bulk_modulus",
                    "jv_shear_modulus": "shear_modulus",
                    "jv_eps_static": "eps_static",
                    "jv_magmom": "magmom",
                },
                "jarvis",
            )
            if "jv_spacegroup" in df.columns:
                # spacegroup e texto (o 3DSC traz "PMMM"); o JARVIS traz numero.
                jv_sg = df["jv_spacegroup"].map(
                    lambda v: None if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)
                )
                df["spacegroup"] = df["spacegroup"].where(df["spacegroup"].notna(), jv_sg)
                df = df.drop(columns=["jv_spacegroup"])

    for prop in PROPERTIES:
        if prop not in df.columns:
            df[prop] = np.nan
    log.warning(
        "propriedades sem fonte aberta em escala ficam ausentes",
        extra=ctx(properties=["lambda", "omega_log", "DOS_EF", "phonon_freq"]),
    )
    return df


# --------------------------------------------------------------------------
# Qualidade e splits
# --------------------------------------------------------------------------


def assign_quality(df):
    df = df.copy()

    def tier(row):
        has_struct = isinstance(row.get("structure_cif"), str) and bool(row["structure_cif"].strip())
        n_props = sum(
            1
            for p in ("band_gap", "e_above_hull", "debye_T", "formation_energy", "bulk_modulus")
            if pd.notna(row.get(p))
        )
        if has_struct and n_props >= 3:
            return "A"
        if has_struct:
            return "B"
        if n_props >= 1:
            return "C"
        return "D"

    df["quality_tier"] = df.apply(tier, axis=1)
    log.info("quality_tier", extra=ctx(counts=df["quality_tier"].value_counts().to_dict()))
    return df


def make_splits(df, holdout_family, seed):
    """Split estratificado por familia, por material (uma linha por material)."""
    df = df.copy()
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    df["family_holdout"] = False

    for family, g in df.groupby("family", sort=False):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        if family == holdout_family and n >= 20:
            df.loc[idx, "split"] = "test"
            df.loc[idx, "family_holdout"] = True
            log.info("familia escondida inteira no teste", extra=ctx(family=family, rows=n))
            continue
        n_test = max(1, int(round(n * 0.10))) if n >= 10 else 0
        n_val = max(1, int(round(n * 0.10))) if n >= 10 else 0
        df.loc[idx[:n_test], "split"] = "test"
        df.loc[idx[n_test : n_test + n_val], "split"] = "val"
    log.info("splits gerados", extra=ctx(counts=df["split"].value_counts().to_dict(), seed=seed))
    return df


# --------------------------------------------------------------------------
# Gate (DATASETS.md 5.6)
# --------------------------------------------------------------------------


def run_gate(df, audit):
    checks = {}

    dup_formula = int(df["formula_reduced"].duplicated().sum())
    checks["formula_duplicada"] = {"value": dup_formula, "ok": dup_formula == 0}

    multi = df.groupby("material_id")["split"].nunique()
    checks["material_em_dois_splits"] = {"value": int((multi > 1).sum()), "ok": bool((multi <= 1).all())}

    hold = set(df.loc[df["family_holdout"], "family"])
    train_fams = set(df.loc[df["split"] == "train", "family"])
    leak = hold & train_fams
    checks["familia_holdout_no_treino"] = {"value": sorted(leak), "ok": not leak}

    leakage_cols = [c for c in df.columns if re.search(r"(?i)hc1|hc2|meissner|energy_gap|specific_heat", c)]
    checks["colunas_de_vazamento"] = {"value": leakage_cols, "ok": not leakage_cols}

    tc_by_split = df.groupby("split")["Tc_K"].agg(["count", "mean", "median", "std"]).round(3)
    checks["tc_por_split"] = tc_by_split.to_dict(orient="index")

    miss = df.groupby(["family", "label_state"])[PROPERTIES].apply(lambda g: g.isna().mean().round(3))
    audit["missingness_por_familia_label"] = {
        str(k[0]) + "|" + str(k[1]): {p: float(v) for p, v in row.items()}
        for k, row in miss.iterrows()
    }

    test = df[(df["split"] == "test") & df["Tc_K"].notna()]
    train = df[(df["split"] == "train") & df["Tc_K"].notna()]
    if len(test) and len(train):
        fam_mean = train.groupby("family")["Tc_K"].mean()
        pred = test["family"].map(fam_mean).fillna(train["Tc_K"].mean())
        mae = float((pred - test["Tc_K"]).abs().mean())
        checks["baseline_composicao_mae"] = {"value": round(mae, 3), "n_test": int(len(test))}
    checks["baseline_allen_dynes"] = {
        "value": "nao calculavel",
        "reason": "lambda e omega_log ausentes em 100% das linhas (nenhuma fonte aberta em escala)",
    }

    audit["gate"] = checks
    failed = [k for k, v in checks.items() if isinstance(v, dict) and v.get("ok") is False]
    log.info("gate executado", extra=ctx(failed=failed))
    if failed:
        log.error("gate falhou", extra=ctx(failed=failed))
    return audit


# --------------------------------------------------------------------------
# Escrita
# --------------------------------------------------------------------------


def write_outputs(df, audit, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    struct_dir = out_dir / "structures"
    if struct_dir.exists():
        shutil.rmtree(struct_dir)
    struct_dir.mkdir(parents=True)

    paths = []
    for _, row in df.iterrows():
        cif = row.get("structure_cif")
        if isinstance(cif, str) and cif.strip():
            p = struct_dir / (str(row["material_id"]) + ".cif")
            p.write_text(cif, encoding="utf-8")
            paths.append(str(p.relative_to(out_dir)))
        else:
            paths.append("")
    df = df.copy()
    df["structure_path"] = paths

    ordered = [c for c in CANONICAL_COLUMNS if c in df.columns]
    drop_helpers = {
        "structure_path",
        "formula_raw",
        "spacegroup_raw",
        "family_hint",
        "has_structure",
        "year",
        "Tc_mean",
        "n_meas",
        "L_max",
    }
    extra = [c for c in df.columns if c not in ordered and c not in drop_helpers]
    df = df[ordered + extra + ["structure_path"]]

    parquet_path = out_dir / "canonical.parquet"
    df.to_parquet(parquet_path, index=False)
    log.info("parquet escrito", extra=ctx(path=str(parquet_path), rows=len(df)))

    jsonl_path = out_dir / "canonical.jsonl"
    drop = [c for c in ("structure_cif",) if c in df.columns]
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in df.drop(columns=drop).to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    log.info("jsonl escrito", extra=ctx(path=str(jsonl_path), rows=len(df)))

    audit["sources"] = {k: v.__dict__ for k, v in SOURCES.items()}
    audit["rows"] = int(len(df))
    audit["columns"] = list(df.columns)
    audit["counts"] = {
        "family": df["family"].value_counts().to_dict(),
        "label_state": df["label_state"].value_counts().to_dict(),
        "split": df["split"].value_counts().to_dict(),
        "quality_tier": df["quality_tier"].value_counts().to_dict(),
        "pressure_state": df["pressure_state"].value_counts().to_dict(),
    }
    audit["missing_rate"] = {p: round(float(df[p].isna().mean()), 4) for p in PROPERTIES}
    audit["tc_stats"] = {
        "count": int(df["Tc_K"].notna().sum()),
        "mean": round(float(df["Tc_K"].mean()), 3) if df["Tc_K"].notna().any() else None,
        "max": round(float(df["Tc_K"].max()), 3) if df["Tc_K"].notna().any() else None,
    }
    # Amostra pequena e versionada: prova o esquema sem carregar o dataset inteiro.
    sample_path = out_dir / "sample.jsonl"
    n_sample = min(200, len(df))
    with sample_path.open("w", encoding="utf-8") as fh:
        for rec in df.drop(columns=drop).head(n_sample).to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    log.info("amostra escrita", extra=ctx(path=str(sample_path), rows=n_sample))

    audit_path = out_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("audit escrito", extra=ctx(path=str(audit_path)))

    card = build_card(df, audit)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    log.info("card escrito", extra=ctx(path=str(out_dir / "README.md")))


def build_card(df, audit):
    lines = [
        "# Delta-SuperCon - dataset canonico",
        "",
        "Gerado por scripts/build_dataset.py em "
        + datetime.now(timezone.utc).isoformat(timespec="seconds")
        + ".",
        "",
        "## Fontes",
        "",
        "| fonte | versao | linhas | sha256 |",
        "|---|---|---|---|",
    ]
    for name, info in SOURCES.items():
        # Fontes de propriedades nao geram linha: entram por join de formula.
        rows = str(info.rows) if info.rows else "join"
        lines.append("| " + name + " | " + info.version + " | " + rows + " | " + info.sha256[:16] + " |")
    lines += [
        "",
        "## Contagens",
        "",
        "- linhas: " + str(len(df)),
        "- materiais unicos: " + str(df["material_id"].nunique()),
        "- Tc disponivel: " + str(int(df["Tc_K"].notna().sum())),
        "",
        "### familia",
        "",
    ]
    for k, v in df["family"].value_counts().items():
        lines.append("- " + str(k) + ": " + str(v))
    lines += ["", "### label_state", ""]
    for k, v in df["label_state"].value_counts().items():
        lines.append("- " + str(k) + ": " + str(v))
    lines += ["", "### split", ""]
    for k, v in df["split"].value_counts().items():
        lines.append("- " + str(k) + ": " + str(v))
    lines += ["", "## Taxa de ausencia por propriedade", "", "| propriedade | ausente |", "|---|---|"]
    for p, r in audit["missing_rate"].items():
        lines.append("| " + p + " | " + format(r, ".1%") + " |")
    lines += [
        "",
        "## Gate",
        "",
        json.dumps(audit["gate"], indent=2, ensure_ascii=False, default=str),
        "",
        "## Notas",
        "",
        "- lambda, omega_log, DOS_EF e phonon_freq nao tem fonte aberta em escala:",
        "  ficam ausentes e o bit correspondente do missingness_mask e 0.",
        "- Tc_supercon do JARVIS-DFT e rotulo calculado, nao experimental: nao entra como rotulo.",
        "- structure_cif fica no Parquet; o JSONL referencia structure_path.",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Monta o dataset canonico do Delta-SuperCon")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--max-supercon", type=int, default=None)
    ap.add_argument("--max-3dsc", type=int, default=None)
    ap.add_argument("--no-jarvis", action="store_true")
    ap.add_argument("--holdout-family", default="heavy_fermion")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(args.verbose)
    log.info(
        "build_dataset iniciado",
        extra=ctx(
            cwd=str(ROOT),
            out=args.out,
            seed=args.seed,
            holdout_family=args.holdout_family,
            max_supercon=args.max_supercon,
            max_3dsc=args.max_3dsc,
            jarvis=not args.no_jarvis,
        ),
    )

    audit = {}
    cif_dir = RAW / "3dsc" / "MP" / "cifs"

    with Stage("ingestao"):
        frames = [
            load_supercon(args.max_supercon),
            load_3dsc_mp(cif_dir, args.max_3dsc),
            load_foundry(args.max_supercon),
        ]
        df = pd.concat(frames, ignore_index=True)
        for name, info in SOURCES.items():
            info.rows = int((df["source"] == name).sum())
        log.info("ingestao concluida", extra=ctx(rows=len(df), sources=df["source"].value_counts().to_dict()))

    with Stage("normalizacao"):
        df["formula_reduced"] = df["formula_raw"].map(reduce_formula)
        bad = int(df["formula_reduced"].isna().sum())
        if bad:
            log.warning("formulas nao parseaveis descartadas", extra=ctx(rows=bad))
        df = df[df["formula_reduced"].notna()].copy()
        df["spacegroup"] = df["spacegroup_raw"].astype("string").replace({"None": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
        df["family"] = df["family_hint"].where(df["family_hint"].notna(), df["formula_reduced"].map(infer_family))
        log.info("normalizacao concluida", extra=ctx(rows=len(df)))

    with Stage("dedupe"):
        df = dedupe_structures(df)

    # resolve_labels roda ANTES do merge entre fontes: a regra de Stanev
    # (media se sigma < 5 K, senao exclui) precisa ver as varias medicoes da
    # mesma formula. Depois do merge ja existe uma linha por formula e a
    # regra virava no-op (n_meas sempre 1).
    with Stage("rotulos"):
        df = resolve_labels(df)

    with Stage("merge entre fontes"):
        df = merge_across_sources(df)

    with Stage("pressao"):
        df = resolve_pressure(df)

    with Stage("propriedades"):
        df = join_properties(df, use_jarvis=not args.no_jarvis)

    with Stage("qualidade"):
        df = assign_quality(df)

    with Stage("splits"):
        df = make_splits(df, args.holdout_family, args.seed)

    with Stage("identidade"):
        df["material_id"] = [
            make_material_id("material", r["formula_reduced"], None) for _, r in df.iterrows()
        ]
        df["missingness_mask"] = [missingness_mask(r) for r in df.to_dict(orient="records")]

    with Stage("gate"):
        audit = run_gate(df, audit)

    with Stage("escrita"):
        write_outputs(df, audit, Path(args.out))

    log.info("build_dataset concluido", extra=ctx(rows=len(df), log=str(_LOG_PATH), out=args.out))
    print("ok: " + str(len(df)) + " linhas -> " + args.out + "  (log: " + str(_LOG_PATH) + ")", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
