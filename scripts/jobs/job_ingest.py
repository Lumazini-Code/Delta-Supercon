# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
#   "h5py",
# ]
# ///
"""Ingestao de uma fonte para o dataset canonico, rodando no HF Jobs.

Baixa a fonte original direto na infraestrutura do Hub, normaliza para o
esquema canonico e grava as partes em /data/parts/<fonte>/ (volume montado no
repo do dataset). Nenhum byte passa pela maquina do usuario.

Uso (dentro do Job):
    python job_ingest.py --source supercon --out /data
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

UA = {"User-Agent": "delta-supercon/0.1 (dataset build)"}
CHUNK_ROWS = 20000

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("job")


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
        hint.isin(set(SC_CLASS_MAP.values())), hint,
        df["formula_reduced"].map(infer_family),
    )

    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
    # Tc <= 0 nao e medicao: fonte que grava 0 para "sem transicao" ensina
    # Tc=0 ao modelo (PROJECT 3). Vira NaN; o sinal real e a censura L.
    n_zero = int((tc.notna() & (tc <= 0)).sum())
    if n_zero:
        log.warning("tc_zero_anulado source=%s rows=%d", source, n_zero)
    df["Tc_K"] = tc.where(tc > 0)
    tc = df["Tc_K"]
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
    # has_cif existe para o merge decidir a linha vencedora sem decodificar o
    # CIF (ele e ~78% dos bytes de cada parte); sem a coluna o merge le
    # structure_cif inteiro na passada 1.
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


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("cache hit %s (%d bytes)", dest.name, dest.stat().st_size)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("baixando %s", url)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=1800) as r, dest.open("wb") as f:
        total = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            total += len(b)
    log.info("baixado %s (%d bytes)", dest.name, total)
    return dest


def sha_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Fontes
# --------------------------------------------------------------------------

SUPERCON_URL = "https://mdr.nims.go.jp/filesets/2347b413-9c15-43b7-90e6-41fe9243b1a5/download"
D3SC_MP_URL = "https://ndownloader.figshare.com/files/43042882"
D3SC_ICSD_URL = "https://ndownloader.figshare.com/files/43042909"
JARVIS_URL = "https://ndownloader.figshare.com/files/64391379"


def src_supercon(cache):
    p = download(SUPERCON_URL, cache / "supercon.txt")
    sha = sha_of(p)
    df = pd.read_csv(p, sep="\t", low_memory=False, skiprows=[1])
    log.info("supercon linhas=%d", len(df))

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


def src_3dsc(cache):
    p = download(D3SC_MP_URL, cache / "3DSC_MP.tar.gz")
    sha = sha_of(p)
    with tarfile.open(p) as tf:
        members = [m for m in tf.getmembers() if not Path(m.name).name.startswith("._")]
        csv_m = next(m for m in members if m.name.endswith("3DSC_MP.csv"))
        raw = tf.extractfile(csv_m).read().decode("utf-8", "replace")
        cif_index = {}
        for m in members:
            if m.name.endswith(".cif"):
                cif_index[Path(m.name).name] = tf.extractfile(m).read().decode("utf-8", "replace")
    log.info("3dsc cifs=%d", len(cif_index))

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


def src_3dsc_icsd(cache):
    """3DSC_ICSD: so rotulo (formula, Tc, id ICSD), sem estrutura."""
    p = download(D3SC_ICSD_URL, cache / "3DSC_ICSD.csv")
    sha = sha_of(p)
    df = pd.read_csv(p, skiprows=1)
    log.info("3dsc_icsd linhas=%d", len(df))
    out = empty_frame(len(df))
    out["formula_reduced"] = df["formula_sc"].map(reduce_formula)
    out["Tc_K"] = pd.to_numeric(df["tc"], errors="coerce")
    return finalize_part(out, "3dsc_icsd", "2023-06", sha)


def src_jarvis(cache):
    p = download(JARVIS_URL, cache / "jdft_3d.json.zip")
    sha = sha_of(p)
    import zipfile
    with zipfile.ZipFile(p) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        data = json.loads(z.read(name))
    log.info("jarvis registros=%d", len(data))

    from pymatgen.core import Lattice, Structure

    rows = []
    for rec in data:
        red = reduce_formula(rec.get("formula"))
        if not red:
            continue
        cif = ""
        atoms = rec.get("atoms") or {}
        try:
            st = Structure(Lattice(atoms["lattice_mat"]), atoms["elements"],
                           atoms["coords"], coords_are_cartesian=True)
            cif = st.to(fmt="cif")
        except Exception:
            cif = ""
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
        })
    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "jarvis_dft", "jdft_3d-9-24-2025", sha)


# --------------------------------------------------------------------------
# JARVIS edos_pdos: DOS eletronico no nivel de Fermi (a coluna DOS_EF)
# --------------------------------------------------------------------------
# O arquivo do figshare (14745327, 154 MB) e um zip com um JSON de 55.659
# registros: jid, atoms, edos_up (300 pontos) e pdos_elast.
#
# A grade de energia NAO vem no arquivo. Medida contra o XML do JARVIS
# (JVASP-90856, 5000 pontos): edos_up = interp(linspace(-5, 9.95, 300)) com
# correlacao 1.0000. E_F cai no indice 100 (energia 0.0 eV).
#
# O edos_up e normalizado pelo NELECT (numero de eletrons): a soma do array
# bate com 2 x integral do DOS spin-up ate E_F em 13 de 20 materiais (razao
# 1.000-1.002); em 2 spin-polarizados a razao e 0.5 (o arquivo traz so o
# spin-up) e em 5 a razao e 0.89-0.97 (versao diferente do XML). Por isso o
# valor gravado e o DOS em E_F normalizado pelo NELECT, nao o valor cru.
EDOS_URL = "https://ndownloader.figshare.com/files/29216859"
EDOS_GRID = np.linspace(-5.0, 9.95, 300)
EDOS_EF_IDX = 100          # indice de E_F (0.0 eV) na grade


def src_jarvis_edos(cache):
    p = download(EDOS_URL, cache / "edos_pdos.json.zip")
    sha = sha_of(p)
    import zipfile

    with zipfile.ZipFile(p) as z:
        name = next(n for n in z.namelist() if n.endswith(".json"))
        data = json.loads(z.read(name))
    log.info("jarvis edos registros=%d", len(data))

    rows = []
    for rec in data:
        atoms = rec.get("atoms") or {}
        els = atoms.get("elements") or []
        if not els:
            continue
        # formula a partir dos elementos (o arquivo nao traz formula)
        try:
            from pymatgen.core import Composition
            red = Composition("".join(els)).reduced_formula
        except Exception:
            continue
        e = rec.get("edos_up") or []
        dos_ef = None
        if len(e) == len(EDOS_GRID):
            v = float(e[EDOS_EF_IDX])
            if np.isfinite(v) and v >= 0:
                dos_ef = v
        rows.append({
            "formula_reduced": red,
            "spacegroup": "",
            "structure_cif": "",
            "DOS_EF": dos_ef,
        })
    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "jarvis_edos", "edos_pdos-8-18-2021", sha)


# --------------------------------------------------------------------------
# phonondb.org: fonons de primeira ordem (debye_T, phonon_freq)
# --------------------------------------------------------------------------
# API JSON aberta (NSF, atualizada 2026-11-13): 4.000 materiais, 71.997
# escalares. A lista (/api/materials?limit=200&offset=N) NAO traz os escalares
# — eles vem do detalhe (/api/materials/<id>), ~0,65 s cada, entao sao 4.000
# requisicoes (~5 min com 8 threads). Nao ha endpoint bulk (todos dao 404).
#
# Escalares uteis: debye_temperature (K), max_frequency (THz), gruneisen,
# kappa_total (W/m/K), average_lifetime (ps). O canonical guarda debye_T (K)
# e phonon_freq (cm^-1, como o matbench_phonons: 1 THz = 33.356 cm^-1).
PHONONDB_LIST = "https://phonondb.org/api/materials?limit=200&offset=%d"
PHONONDB_DETAIL = "https://phonondb.org/api/materials/%s"
PHONONDB_CIF = "https://phonondb.org/api/materials/%s/cif"
THZ_TO_CM1 = 33.35641


def _pdb_get(url, timeout=60, retries=3):
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            if attempt == retries:
                break
            time.sleep(2 ** attempt)
    raise last


def src_phonondb(cache):
    from concurrent.futures import ThreadPoolExecutor

    # 1) lista paginada (200 por pagina, 20 paginas)
    items = []
    off = 0
    while True:
        raw = _pdb_get(PHONONDB_LIST % off)
        d = json.loads(raw)
        page = d.get("items") or []
        items.extend(page)
        off += len(page)
        if not page or off >= int(d.get("total") or 0):
            break
    log.info("phonondb lista=%d", len(items))

    # 2) detalhe de cada material (traz os escalares)
    def detail(it):
        mid = it["material_id"]
        try:
            d = json.loads(_pdb_get(PHONONDB_DETAIL % mid))
        except Exception as e:
            log.warning("phonondb detalhe falhou %s: %s", mid, str(e)[:80])
            return None
        sc = {}
        for s in d.get("scalars") or []:
            sc[s.get("name")] = s.get("value")
        return {
            "material_id": mid,
            "formula_pretty": d.get("formula_pretty") or it.get("formula_pretty"),
            "space_group_number": d.get("space_group_number"),
            "debye_T": sc.get("debye_temperature"),
            "max_frequency": sc.get("max_frequency"),
            "gruneisen": sc.get("gruneisen"),
            "kappa_total": sc.get("kappa_total"),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = [r for r in ex.map(detail, items) if r]
    log.info("phonondb detalhes=%d", len(rows))

    # 3) CIF de cada material (a estrutura e a do OQMD/MP/Alexandria)
    def cif_of(r):
        try:
            return _pdb_get(PHONONDB_CIF % r["material_id"]).decode("utf-8", "replace")
        except Exception:
            return ""

    with ThreadPoolExecutor(max_workers=8) as ex:
        cifs = list(ex.map(cif_of, rows))
    log.info("phonondb cifs=%d", sum(1 for c in cifs if c))

    out_rows = []
    for r, cif in zip(rows, cifs):
        red = reduce_formula(r.get("formula_pretty"))
        if not red:
            continue
        mf = r.get("max_frequency")
        out_rows.append({
            "formula_reduced": red,
            "spacegroup": str(r.get("space_group_number") or ""),
            "structure_cif": cif,
            "debye_T": r.get("debye_T"),
            "phonon_freq": (float(mf) * THZ_TO_CM1) if isinstance(mf, (int, float)) else None,
        })
    df = pd.DataFrame(out_rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    sha = hashlib.sha256(json.dumps(sorted(r["material_id"] for r in rows)).encode()).hexdigest()
    return finalize_part(out, "phonondb", "phonondb-2026-11-13", sha)


# --------------------------------------------------------------------------
# MP Phonon Database v1.1 (Zenodo 20196565): debye_T e phonon_freq
# --------------------------------------------------------------------------
# 88 tars (79 GB) por faixa de mp-id, 26.413 materiais. Cada tar traz
# data_share_V3/mp-<id>/06_harmonic_phonons/summary.json.gz com os escalares:
# max_frequency (THz), debye_temperature (K, so quando nao ha modo imaginario),
# e_above_hull, symmetry.number, has_imaginary_modes, predicted_phonon_stable.
#
# O tar e lido em STREAMING (tarfile mode "r|") e so o summary.json.gz e
# extraido: os 79 GB nunca tocam o disco. Medido no HF Job: 8 streams em
# paralelo dao 5,1 MB/s (1 conexao: 2,5 MB/s; 4: 3,2 MB/s) -> ~4,3 h.
# Range request funciona (206) mas o Zenodo devolve 429 sob rajada.
MPPHONON_REC = "https://zenodo.org/api/records/20196565"
MPPHONON_WORKERS = 8


def src_mp_phonon(cache):
    from concurrent.futures import ThreadPoolExecutor

    rec = json.loads(_pdb_get(MPPHONON_REC, timeout=300))
    files = rec.get("files", [])
    man = next(f for f in files if f["key"] == "manifest.tsv")
    raw = _pdb_get(man["links"]["self"], timeout=300).decode("utf-8", "replace")
    tars = []
    for line in raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        key = parts[0]
        f = next((x for x in files if x["key"] == key), None)
        if f is None:
            continue
        tars.append({"key": key, "size": f["size"],
                     "url": f["links"]["self"], "sha256": parts[5]})
    log.info("mp_phonon tars=%d", len(tars))

    def one(t):
        """Le um tar em streaming e devolve os summary.json.gz dele."""
        import gzip
        import tarfile

        out = []
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(t["url"], headers=UA)
                with urllib.request.urlopen(req, timeout=1800) as r:
                    tf = tarfile.open(fileobj=r, mode="r|")
                    for m in tf:
                        if not m.name.endswith("summary.json.gz"):
                            continue
                        try:
                            j = json.loads(gzip.decompress(
                                tf.extractfile(m).read()))
                        except Exception:
                            continue
                        out.append(j)
                return out
            except Exception as e:
                log.warning("mp_phonon tar falhou %s tentativa=%d err=%s",
                            t["key"], attempt, str(e)[:120])
                if attempt == 3:
                    return out
                time.sleep(5 * attempt)
        return out

    rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=MPPHONON_WORKERS) as ex:
        for chunk in ex.map(one, tars):
            done += 1
            for j in chunk:
                red = reduce_formula(j.get("formula_pretty"))
                if not red:
                    continue
                mf = j.get("max_frequency")
                sym = j.get("symmetry") or {}
                rows.append({
                    "formula_reduced": red,
                    "spacegroup": str(sym.get("number") or ""),
                    "structure_cif": "",
                    "debye_T": j.get("debye_temperature"),
                    "phonon_freq": (float(mf) * THZ_TO_CM1)
                                   if isinstance(mf, (int, float)) else None,
                    "e_above_hull": j.get("e_above_hull"),
                })
            if done % 8 == 0:
                log.info("mp_phonon tars=%d/%d linhas=%d", done, len(tars),
                         len(rows))
    log.info("mp_phonon lidos=%d linhas=%d", done, len(rows))

    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    sha = hashlib.sha256("".join(t["sha256"] for t in tars).encode()).hexdigest()
    return finalize_part(out, "mp_phonon", "mp-phonon-v1.1", sha)


# --------------------------------------------------------------------------
# UCI Superconductivity (Hamidieh 2018): rotulos de Tc, so composicao
# --------------------------------------------------------------------------
# 21.263 linhas, 15.542 materiais unicos, Tc 0.00021-185 K. Sem estrutura
# cristalina (has_cif=False) — e baseline de composicao, nunca entrada da
# torre de fisica. Overlap medido com supercon_mdr: 12.186 de 15.295 formulas
# reduzidas; 3.109 novas.
UCI_URL = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"


def src_uci(cache):
    import zipfile

    p = download(UCI_URL, cache / "uci_superconductivity.zip")
    sha = sha_of(p)
    with zipfile.ZipFile(p) as z:
        name = next(n for n in z.namelist() if n.endswith("unique_m.csv"))
        raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw))
    log.info("uci linhas=%d", len(df))

    out = empty_frame(len(df))
    out["formula_reduced"] = df["material"].map(reduce_formula)
    out["Tc_K"] = pd.to_numeric(df["critical_temp"], errors="coerce")
    out["spacegroup"] = ""
    out["structure_cif"] = ""
    return finalize_part(out, "uci", "uci-hamidieh-2018", sha)


# --------------------------------------------------------------------------
# SCQuest (MaterialsAtlas): lambda, wlog_K, pressure_GPa e Tc ate 473 K
# --------------------------------------------------------------------------
# API publica aberta (lista e detalhe sem login); o CIF e o export.csv exigem
# o Bearer token da conta (localStorage mtoolbox.authToken -> SCQUEST_TOKEN).
# /api/stats: 52.459 grupos, 58.357 resultados de Tc, pressao 0-600 GPa.
#
# A lista (/api/structures?limit=100&page=N) da 100 por pagina (525 paginas) e
# NAO traz os escalares; eles vem do detalhe (/api/structures/<id>), ~14 req/s
# com 8 threads -> 52.459 grupos em ~1 h. O CIF sai em /scquest/cifs/<id>.cif.
#
# Tc_kind: 73% dos registros sao 'calc' (Tc previsto por DFT, nao medido).
# So o 'exp' entra em Tc_K: o merge deriva label_state de Tc_K > 0, entao
# gravar um Tc calculado como se fosse medido contaminaria os rotulos. As
# propriedades (lambda, omega_log, pressao) entram de qualquer registro.
SCQUEST_BASE = "https://materialsatlas.org/scquest"
SCQUEST_WORKERS = 8


def _scq_get(url, token=None, timeout=90, retries=3):
    hdr = {"User-Agent": UA["User-Agent"]}
    if token:
        hdr["Authorization"] = "Bearer " + token
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            # 429 e cota diaria de CIF: retry nao resolve e prende o Job
            # (23 mil CIFs x 3 tentativas com backoff). Falha na hora.
            if "429" in str(e):
                raise
            if attempt == retries:
                break
            time.sleep(2 ** attempt)
    raise last


def src_scquest(cache):
    from concurrent.futures import ThreadPoolExecutor

    token = os.environ.get("SCQUEST_TOKEN", "").strip()
    log.info("scquest token=%s", "sim" if token else "nao (sem CIF)")

    # 1) lista paginada (100 por pagina)
    ids = []
    page = 1
    while True:
        raw = _scq_get("%s/api/structures?limit=100&page=%d" % (SCQUEST_BASE, page))
        d = json.loads(raw)
        items = d.get("results") or []
        ids += [x["id"] for x in items]
        if len(items) < 100 or len(ids) >= int(d.get("total") or 0):
            break
        page += 1
    log.info("scquest grupos=%d", len(ids))

    # 2) detalhe de cada grupo (traz os registros com os escalares)
    def detail(gid):
        try:
            return json.loads(_scq_get("%s/api/structures/%s" % (SCQUEST_BASE, gid)))
        except Exception as e:
            log.warning("scquest detalhe falhou %s: %s", gid, str(e)[:80])
            return None

    recs = []
    done = 0
    with ThreadPoolExecutor(max_workers=SCQUEST_WORKERS) as ex:
        for d in ex.map(detail, ids):
            done += 1
            if d:
                recs.extend(d.get("records") or [])
            if done % 2000 == 0:
                log.info("scquest detalhes=%d/%d registros=%d", done, len(ids), len(recs))
    log.info("scquest registros=%d", len(recs))

    # 3) agrega por formula: o canonical e uma linha por formula. Vence o
    # registro experimental de maior Tc; sem experimental, o de maior lambda.
    best = {}
    for r in recs:
        red = reduce_formula(r.get("reduced_formula") or r.get("formula"))
        if not red:
            continue
        tc = r.get("Tc_K")
        is_exp = (r.get("Tc_kind") == "exp") and isinstance(tc, (int, float)) and tc > 0
        lam = r.get("lambda_value")
        key = (1 if is_exp else 0, tc if is_exp else 0.0,
               lam if isinstance(lam, (int, float)) else -1.0)
        cur = best.get(red)
        if cur is None or key > cur[0]:
            best[red] = (key, r, is_exp)

    log.info("scquest formulas=%d (exp=%d)", len(best),
             sum(1 for v in best.values() if v[2]))

    # 4) CIF dos grupos que tem geometria (exige token)
    # A conta tem cota DIARIA de CIF ("Daily CIF export limit reached; resets
    # at 00:00 UTC", HTTP 429). Sem tratar isso o Job fica em retry e morre no
    # timeout sem gravar nada: ao ver o 429 diario a fase de CIF para e o
    # resto (escalares) e gravado.
    cif_stop = {"hit": False}

    def cif_of(gid):
        if not token or cif_stop["hit"]:
            return ""
        try:
            return _scq_get("%s/cifs/%s.cif" % (SCQUEST_BASE, gid), token).decode(
                "utf-8", "replace")
        except Exception as e:
            msg = str(e)
            if "429" in msg:
                cif_stop["hit"] = True
                log.warning("scquest cota diaria de CIF esgotada; parando a "
                            "fase de CIF (escalares seguem)")
            return ""

    rows = []
    for red, (_k, r, is_exp) in best.items():
        rows.append({
            "formula_reduced": red,
            "spacegroup": str(r.get("spacegroup_number") or ""),
            "structure_cif": "",
            "Tc_K": r.get("Tc_K") if is_exp else None,
            "pressure_GPa": r.get("pressure_GPa"),
            "lambda": r.get("lambda_value"),
            "omega_log": r.get("wlog_K"),
            "e_above_hull": None,
            "_cif_id": r.get("id") if r.get("geometry_cif") else None,
        })
    log.info("scquest linhas=%d com cif_id=%d", len(rows),
             sum(1 for x in rows if x["_cif_id"]))

    if token:
        cif_ids = [x["_cif_id"] for x in rows if x["_cif_id"]]
        with ThreadPoolExecutor(max_workers=SCQUEST_WORKERS) as ex:
            cifs = list(ex.map(cif_of, cif_ids))
        it = iter(cifs)
        for x in rows:
            if x["_cif_id"]:
                x["structure_cif"] = next(it, "")
        log.info("scquest cifs=%d", sum(1 for c in cifs if c))

    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    sha = hashlib.sha256(json.dumps(sorted(best)).encode()).hexdigest()
    return finalize_part(out, "scquest", "scquest-2026-12-24", sha)



# --------------------------------------------------------------------------
# SCDB (isspfml.cn): Tc experimental, pressao de medicao e Tc sob pressao
# --------------------------------------------------------------------------
# API aberta /api/v1/materials?page=N&per_page=100: 3.239 materiais em 33
# paginas (per_page=100; page_size/limit sao ignorados e voltam 25).
# 3.046 sao experimentais e 193 sao Tc previsto por DFT (CALYPSO/DFPT):
# como no SCQuest, so o experimental vira rotulo — gravar Tc calculado em
# Tc_K contaminaria label_state (o merge deriva de Tc_K > 0).
# Nao ha CIF (o endpoint /cif da 404): has_cif=False.
# tc_under_pressure traz 1.501 pontos (pressao, Tc) em 919 registros; o
# pressure_GPa da linha e a pressao do ponto de maior Tc (a mesma regra do
# Tc_K: o valor de destaque do registro). synthesis_pressure vem em atm e
# e pressao de sintese, nao de medicao — nao entra em pressure_GPa.
SCDB_URL = "http://isspfml.cn/api/v1/materials?page=%d&per_page=100"
SCDB_ATM_TO_GPA = 1.01325e-4


def _scdb_get(url, timeout=60, retries=3):
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            log.warning("scdb falhou tentativa=%d url=%s err=%s",
                        attempt, url, str(e)[:120])
            time.sleep(3 * attempt)
    raise last


def src_scdb(cache):
    items = []
    page = 1
    while True:
        d = json.loads(_scdb_get(SCDB_URL % page))
        batch = d.get("items") or []
        items += batch
        total = int(d.get("total") or 0)
        log.info("scdb pagina=%d itens=%d acumulado=%d/%d",
                 page, len(batch), len(items), total)
        if not batch or len(items) >= total:
            break
        page += 1
    log.info("scdb materiais=%d", len(items))

    # Uma linha por formula (o canonical e uma linha por formula): entre os
    # registros experimentais da mesma formula vence o de maior Tc.
    best = {}
    for x in items:
        if not x.get("experimental"):
            continue
        red = reduce_formula(x.get("chemical_composition"))
        if not red:
            continue
        tc = x.get("tc_value")
        if not isinstance(tc, (int, float)) or tc <= 0:
            continue
        cur = best.get(red)
        if cur is None or tc > cur.get("tc_value", 0):
            best[red] = x
    log.info("scdb formulas=%d (de %d materiais)", len(best), len(items))

    rows = []
    n_press = 0
    for red, x in best.items():
        press = None
        tcp = x.get("tc_under_pressure") or {}
        ps, ts = tcp.get("pressures") or [], tcp.get("tcs") or []
        if ps and ts and len(ps) == len(ts):
            i = max(range(len(ts)), key=lambda j: ts[j])
            press = float(ps[i])
            n_press += 1
        fam = x.get("superconductor_family") or ""
        rows.append({
            "formula_reduced": red,
            "spacegroup": str(x.get("space_group") or ""),
            "structure_cif": "",
            "Tc_K": float(x["tc_value"]),
            "pressure_GPa": press,
            "debye_T": x.get("debye_temperature_value"),
            "family": {"cuprate": "cuprate",
                       "heavy-fermion": "heavy_fermion"}.get(fam, ""),
        })
    log.info("scdb linhas=%d com pressao=%d", len(rows), n_press)

    df = pd.DataFrame(rows)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    sha = hashlib.sha256(json.dumps(sorted(best)).encode()).hexdigest()
    return finalize_part(out, "scdb", "scdb-2026-12-24", sha)



# --------------------------------------------------------------------------
# HTSC-2025 (github xqh19970407/HTSC-2025): 140 estruturas com Tc previsto
# --------------------------------------------------------------------------
# Benchmark de supercondutores de alta Tc a pressao ambiente PREDITOS por
# DFT/BCS (2023-2025): X2YH6, MXH3, M3XH8, LaH10, MgB2 e LowTc. O Tc do
# arquivo e calculado, nao medido — pela regra do projeto (Tc calculado nao
# vira rotulo, ver PIPELINE 2.3) ele NAO entra em Tc_K: o valor da fonte e a
# estrutura (CIF), que traz 17 formulas novas ao canonical.
# HTSC-2025.json: {chave: {"cif": <texto>, "tc": <float>}}; o CIF e P1
# gerado pelo pymatgen, entao o spacegroup sai do SpacegroupAnalyzer.
HTSC_JSON_URL = ("https://raw.githubusercontent.com/xqh19970407/"
                 "HTSC-2025/main/HTSC-2025.json")


def src_htsc2025(cache):
    from pymatgen.io.cif import CifParser
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    p = download(HTSC_JSON_URL, cache / "HTSC-2025.json")
    sha = sha_of(p)
    d = json.loads(p.read_text(encoding="utf-8"))
    log.info("htsc2025 materiais=%d", len(d))

    rows = []
    n_sg = 0
    for key, v in d.items():
        # a chave e "<classe>-<formula>"; a formula e o que identifica o
        # material (a classe e so o agrupamento do benchmark).
        formula = key.split("-", 1)[1] if "-" in key else key
        red = reduce_formula(formula)
        if not red:
            log.warning("htsc2025 formula invalida key=%s", key)
            continue
        cif = v.get("cif") or ""
        sg = ""
        if cif:
            try:
                s = CifParser.from_str(cif).parse_structures(primitive=False)[0]
                sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
                n_sg += 1
            except Exception as e:
                log.warning("htsc2025 spacegroup falhou key=%s err=%s",
                            key, str(e)[:100])
        rows.append({
            "formula_reduced": red,
            "spacegroup": sg,
            "structure_cif": cif,
            "Tc_K": None,          # Tc previsto por DFT, nao medido
            "pressure_GPa": None,
        })
    log.info("htsc2025 linhas=%d com spacegroup=%d", len(rows), n_sg)

    df = pd.DataFrame(rows)
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    return finalize_part(out, "htsc2025", "htsc-2025", sha)



# --------------------------------------------------------------------------
# Cerqueira et al. (arXiv 2403.13496): hidretos com lambda, omega_log, E_hull
# --------------------------------------------------------------------------
# "Searching Materials Space for Hydride Superconductors at Ambient Pressure"
# (Cerqueira, Sanna, Marques, 2024). O artigo NAO publica o dataset de 150 mil
# compostos: a declaracao de dados diz que tudo esta no manuscrito e no SI.
# O que existe de fato sao as duas tabelas do proprio LaTeX do arXiv
# (tab:propa e tab:propb): 59 hidretos com Tc (Allen-Dynes), omega_log (K),
# omega^2 (K), lambda e E_hull (meV/atom).
#
# O Tc e CALCULADO por DFPT + Allen-Dynes, nao medido — pela regra do projeto
# (Tc calculado nao vira rotulo) ele nao entra em Tc_K. O valor da fonte e
# lambda + omega_log + e_above_hull, que e exatamente o buraco da torre 2.
# E_hull vem em meV/atom e o canonical usa eV/atom (VALIDATION: dH < 0,3 eV/atom).
CERQ_EPRINT = "https://arxiv.org/e-print/2403.13496"
CERQ_TABLES = ("tab:propa", "tab:propb")


def _cerq_rows(tex, label):
    """Linhas de uma tabela do LaTeX: \\ce{formula} & Tc & wlog & w2 & lam & hull."""
    i = tex.index("\\label{%s}" % label)
    j = tex.index("\\end{table}", i)
    block = tex[i:j]
    out = []
    pat = re.compile(
        r"^\s*(%?)\s*\\ce\{([^}]+)\}\s*&\s*([0-9.]+)\s*&\s*([0-9.]+)\s*&"
        r"\s*([0-9.]+)\s*&\s*([0-9.]+)\s*&\s*([0-9.]+)", re.M)
    for m in pat.finditer(block):
        if m.group(1) == "%":
            continue          # linha comentada no fonte: estrutura instavel
        out.append((m.group(2), float(m.group(3)), float(m.group(4)),
                    float(m.group(5)), float(m.group(6)), float(m.group(7))))
    return out


def src_cerqueira_hydride(cache):
    import tarfile

    p = download(CERQ_EPRINT, cache / "cerqueira_2403.13496.tar.gz")
    sha = sha_of(p)
    with tarfile.open(p) as tf:
        name = next(m.name for m in tf.getmembers()
                    if Path(m.name).name == "main.tex")
        tex = tf.extractfile(name).read().decode("utf-8", "replace")

    rows = []
    for label in CERQ_TABLES:
        rows += _cerq_rows(tex, label)
    log.info("cerqueira_hydride linhas=%d", len(rows))

    recs = []
    for formula, tc, wlog, w2, lam, hull in rows:
        red = reduce_formula(formula)
        if not red:
            log.warning("cerqueira_hydride formula invalida %s", formula)
            continue
        recs.append({
            "formula_reduced": red,
            "spacegroup": "",
            "structure_cif": "",
            "Tc_K": None,                 # Tc calculado (DFPT), nao medido
            "pressure_GPa": None,
            "lambda": lam,
            "omega_log": wlog,
            "e_above_hull": hull / 1000.0,  # meV/atom -> eV/atom
        })
    log.info("cerqueira_hydride formulas=%d", len(recs))

    df = pd.DataFrame(recs)
    for c in NUMERIC_PROPS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    out = empty_frame(len(df))
    for c in df.columns:
        if c in out.columns:
            out[c] = df[c].values
    return finalize_part(out, "cerqueira_hydride", "arxiv-2403.13496", sha)


def src_aflow(cache):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("foundry-ml/dataset_debyet_aflow",
                        "data/train-00000-of-00001.parquet", repo_type="dataset")
    sha = sha_of(p)
    df = pd.read_parquet(p)
    out = empty_frame(len(df))
    out["formula_reduced"] = df["formula"].map(reduce_formula)
    out["debye_T"] = pd.to_numeric(df["target"], errors="coerce")
    return finalize_part(out, "aflow_debye", "aflow-2024", sha)


def src_foundry(cache):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("foundry-ml/superconductivity_v1-1",
                        "data/train-00000-of-00001.parquet", repo_type="dataset")
    sha = sha_of(p)
    df = pd.read_parquet(p)
    out = empty_frame(len(df))
    out["formula_reduced"] = df["name"].map(reduce_formula)
    out["Tc_K"] = pd.to_numeric(df["Tc"], errors="coerce")
    return finalize_part(out, "foundry_superconductivity", "stanev-2018", sha)


def src_mp_toolkit(cache):
    from huggingface_hub import hf_hub_download
    import h5py
    from pymatgen.core import Lattice, Structure

    p = hf_hub_download("materials-toolkits/materials-project",
                        "materials-project.tar.gz", repo_type="dataset")
    sha = sha_of(p)
    work = cache / "mp"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(p) as tf:
        tf.extractall(work)

    with h5py.File(work / "data.hdf5", "r") as f:
        cell = f["data/cell"][:]
        pos = f["data/pos"][:]
        z = f["data/z"][:]
        hull = f["data/energy_above_hull"][:]
        epa = f["data/energy_pa"][:]
        idx = f["indexing/num_atoms"][:]
        ids = f["data/material_id"][:]

    rows = []
    for i in range(len(idx) - 1):
        a, b = int(idx[i]), int(idx[i + 1])
        try:
            st = Structure(Lattice(cell[i]), z[a:b].tolist(), pos[a:b].tolist(),
                           coords_are_cartesian=True)
            cif = st.to(fmt="cif")
            red = st.composition.reduced_formula
        except Exception:
            continue
        rows.append({"formula_reduced": red, "structure_cif": cif,
                     "e_above_hull": float(hull[i]),
                     "formation_energy": float(epa[i])})
    log.info("mp toolkit linhas=%d", len(rows))
    df = pd.DataFrame(rows)
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "mp_toolkit", "mp-toolkits", sha)


def src_oqmd_toolkit(cache):
    from huggingface_hub import hf_hub_download
    import h5py
    from pymatgen.core import Lattice, Structure

    p = hf_hub_download("materials-toolkits/oqmd", "oqmd.tar.gz", repo_type="dataset")
    sha = sha_of(p)
    work = cache / "oqmd"
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(p) as tf:
        tf.extractall(work)

    with h5py.File(work / "data.hdf5", "r") as f:
        cell = f["data/cell"][:]
        pos = f["data/pos"][:]
        z = f["data/z"][:]
        hull = f["data/energy_above_hull"][:]
        epa = f["data/energy_pa"][:]
        idx = f["indexing/num_atoms"][:]

    rows = []
    n = len(idx) - 1
    for i in range(n):
        a, b = int(idx[i]), int(idx[i + 1])
        try:
            st = Structure(Lattice(cell[i]), z[a:b].tolist(), pos[a:b].tolist(),
                           coords_are_cartesian=True)
            cif = st.to(fmt="cif")
            red = st.composition.reduced_formula
        except Exception:
            continue
        rows.append({"formula_reduced": red, "structure_cif": cif,
                     "e_above_hull": float(hull[i]),
                     "formation_energy": float(epa[i])})
        if i % 100000 == 0:
            log.info("oqmd progresso %d/%d", i, n)
    log.info("oqmd toolkit linhas=%d", len(rows))
    df = pd.DataFrame(rows)
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "oqmd_toolkit", "oqmd-toolkits", sha)


def src_alexandria(cache):
    from huggingface_hub import hf_hub_download
    from pymatgen.core import Structure

    frames = []
    for i in range(30):
        fn = "data/train-" + format(i, "05d") + "-of-00030.parquet"
        try:
            p = hf_hub_download("atom-int-team/alexandria", fn, repo_type="dataset")
        except Exception as e:
            log.error("shard %d falhou: %s", i, str(e)[:120])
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
        log.info("alexandria shard %d linhas=%d", i, len(rows))
        Path(p).unlink(missing_ok=True)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = empty_frame(len(df))
    for c in df.columns:
        out[c] = df[c].values
    return finalize_part(out, "alexandria", "sAlex-30shards", "streaming")


SOURCES = {
    "supercon": src_supercon,
    "3dsc": src_3dsc,
    "3dsc_icsd": src_3dsc_icsd,
    "jarvis": src_jarvis,
    "jarvis_edos": src_jarvis_edos,
    "phonondb": src_phonondb,
    "mp_phonon": src_mp_phonon,
    "uci": src_uci,
    "scquest": src_scquest,
    "scdb": src_scdb,
    "htsc2025": src_htsc2025,
    "cerqueira_hydride": src_cerqueira_hydride,
    "aflow": src_aflow,
    "foundry": src_foundry,
    "mp_toolkit": src_mp_toolkit,
    "oqmd_toolkit": src_oqmd_toolkit,
    "alexandria": src_alexandria,
}


def write_parts(df, source, out_root, repo):
    """Grava as partes em disco local do Job e envia ao Hub via API.

    Volumes de dataset sao montados read-only no Jobs, entao a escrita no repo
    acontece por upload_file (o Job fala direto com o Hub, sem passar pela
    maquina do usuario).
    """
    from huggingface_hub import HfApi

    out_dir = Path(out_root) / "parts" / source
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()

    api = HfApi()
    n = len(df)
    chunks = [df.iloc[i:i + CHUNK_ROWS] for i in range(0, n, CHUNK_ROWS)]
    for i, chunk in enumerate(chunks):
        p = out_dir / ("part-" + format(i, "04d") + ".parquet")
        chunk.to_parquet(p, index=False, compression="zstd")
        path_in_repo = "parts/" + source + "/" + p.name
        for attempt in range(1, 4):
            try:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=path_in_repo,
                    repo_id=repo,
                    repo_type="dataset",
                    commit_message="ingest " + source + " " + p.name,
                )
                break
            except Exception as e:
                log.warning("upload falhou chunk=%d tentativa=%d err=%s", i, attempt, str(e)[:160])
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
        log.info("parte %s/%s linhas=%d bytes=%d enviada", source, p.name, len(chunk), p.stat().st_size)
    log.info("fonte %s gravada: %d linhas em %d partes", source, n, len(chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out", default="/tmp/work")
    ap.add_argument("--cache", default="/tmp/cache")
    ap.add_argument("--repo", default="Lumazini-Code/delta-supercon")
    args = ap.parse_args()

    t0 = time.monotonic()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    log.info("inicio source=%s out=%s", args.source, args.out)

    df = SOURCES[args.source](cache)
    if df.empty:
        log.error("fonte vazia: %s", args.source)
        return 1
    write_parts(df, args.source, args.out, args.repo)
    log.info("concluido source=%s linhas=%d em %.1fs", args.source, len(df), time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
