# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
#   "numpy",
# ]
# ///
"""Ingere o MP train do Matbench Discovery no dataset canonico.

Fonte: `atom-int-team/materials-project` no Hugging Face — 6 parquets, 1,5 GB,
210.579 linhas. E o MP v2022.10.28, o mesmo do `mp_dump` (108.107 linhas no
canonical), mas com cobertura maior: 155.204 formulas reduzidas contra 106.500.

O ganho medido contra o canonical (2026-12-22):

    formulas novas      6.409
    magmom             26.057  (a propriedade com 20% de ausencia)
    e_above_hull        5.733
    spacegroup          4.602
    band_gap            1.920
    formation_energy        5

O WBM (o outro componente do Matbench Discovery, 256.963 linhas) foi avaliado e
descartado: 314 formulas novas e 47 band_gap. O sAlex ja entrou via alexandria.

Colunas da fonte (40): material_id, formula, space_group_number, crystal_system,
structure (JSON pymatgen), deprecated, uncorrected_energy_per_atom,
energy_per_atom, formation_energy_per_atom, energy_above_hull, is_stable,
equilibrium_reaction_energy_per_atom, band_gap, cbm, vbm, efermi, is_gap_direct,
is_metal, is_magnetic, ordering, total_magnetization, ...

Mapeamento para o canonico:
    formula_reduced   <- formula (via pymatgen)
    structure_cif     <- structure (JSON pymatgen -> CIF)
    spacegroup        <- space_group_number
    band_gap          <- band_gap
    e_above_hull      <- energy_above_hull
    formation_energy  <- formation_energy_per_atom
    magmom            <- total_magnetization
    source            <- "mp_train"
    source_id         <- material_id

Notas medidas na fonte:
  - `theoretical` e True em 89% (31.316 de 35.097 na parte 0) — e o flag do MP
    para estrutura nao observada experimentalmente, nao um defeito. Nao filtra.
  - `deprecated` e True em 163 linhas (0,5%), e essas tem band_gap e
    e_above_hull nulos. Entram mesmo assim (o merge deduplica por formula).

Uso (dentro do Job):
    python job_mp_train.py --limit 5000
    python job_mp_train.py --window 20000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "mp_train"
VERSION = "mp-2022.10.28-matbench"
SRC_REPO = "atom-int-team/materials-project"
SRC_PARTS = ["data/train-%05d-of-00006.parquet" % i for i in range(6)]
WINDOW = 20000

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
    "spacegroup", "structure_cif", "has_cif", "family", "is_organic",
    "label_state", "Tc_K", "Tc_std", "n_measurements", "Tc_censoring_L",
    "pressure_GPa", "pressure_state", "DOS_EF", "lambda", "omega_log",
    "debye_T", "e_above_hull", "band_gap", "missingness_mask", "quality_tier",
    "tc_flags", "n_structures", "split", "family_holdout", "also_in",
    "formation_energy", "bulk_modulus", "shear_modulus", "eps_static",
    "magmom", "phonon_freq", "prop_sources",
]
HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[xX](?![a-z])")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("mp_train")


def reduce_formula(formula):
    """Formula reduzida via pymatgen; None se invalida ou com placeholder."""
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


def is_organic_formula(reduced):
    elems = formula_elements(reduced)
    return "C" in elems and "H" in elems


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
    if "C" in elems and "H" in elems:
        return "organic"
    if "C" in elems and not ({"O"} & elems) and len(elems) <= 3:
        return "carbon"
    if "O" in elems:
        return "oxide"
    return "other"


def structure_to_cif(s):
    """Converte o JSON pymatgen da coluna `structure` em CIF."""
    if not isinstance(s, str) or not s.strip():
        return ""
    try:
        from pymatgen.core import Structure
        st = Structure.from_dict(json.loads(s))
        return st.to(fmt="cif")
    except Exception:
        return ""


def build_rows(df):
    """Converte um bloco da fonte para o esquema canonico."""
    rows = []
    no_cif = 0
    for _, r in df.iterrows():
        red = reduce_formula(r.get("formula"))
        if not red:
            continue
        cif = structure_to_cif(r.get("structure"))
        if not cif:
            no_cif += 1
        sg = r.get("space_group_number")
        rows.append({
            "formula_reduced": red,
            "spacegroup": "" if pd.isna(sg) else str(int(sg)),
            "structure_cif": cif,
            "band_gap": r.get("band_gap"),
            "e_above_hull": r.get("energy_above_hull"),
            "formation_energy": r.get("formation_energy_per_atom"),
            "magmom": r.get("total_magnetization"),
            "source_id": r.get("material_id"),
        })
    if no_cif:
        log.warning("linhas sem estrutura: %d/%d", no_cif, len(df))
    return pd.DataFrame(rows)


def empty_frame(n):
    df = pd.DataFrame(index=range(n))
    numeric = NUMERIC_PROPS | {"Tc_K", "Tc_std", "Tc_censoring_L",
                               "pressure_GPa", "n_measurements",
                               "n_structures", "missingness_mask"}
    for c in CANONICAL_COLUMNS:
        df[c] = np.nan if c in numeric else ""
    df["family_holdout"] = False
    return df


def finalize(df, sha):
    df = df.copy()
    df["source"] = SOURCE
    df["source_version"] = VERSION
    df["source_hash"] = sha
    df["formula_reduced"] = df["formula_reduced"].astype(str)
    df = df[df["formula_reduced"].str.len() > 0].copy()
    df = df[df["formula_reduced"] != "nan"].copy()

    df["family"] = df["formula_reduced"].map(infer_family)
    df["is_organic"] = df["formula_reduced"].map(is_organic_formula)
    df["label_state"] = "unidentified"
    df["Tc_K"] = np.nan
    df["Tc_std"] = 0.0
    df["n_measurements"] = 0
    df["Tc_censoring_L"] = np.nan
    df["pressure_GPa"] = np.nan
    df["pressure_state"] = "absent"
    has_struct = df["structure_cif"].astype(str).str.len() > 0
    df["has_cif"] = has_struct.astype(bool)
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
    """Acumula partes e envia varias por commit (limite de 256 commits/hora)."""

    def __init__(self, repo, prefix, batch_size=1):
        self.repo = repo
        self.prefix = prefix
        self.batch_size = batch_size
        self.pending = []
        self.dir = Path("/tmp/parts")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sent = 0

    def add(self, df, name):
        p = self.dir / name
        df.to_parquet(p, index=False, compression="zstd", compression_level=1)
        self.pending.append((p, self.prefix + "/" + name, len(df)))
        log.info("parte pronta %s linhas=%d bytes=%d (lote %d/%d)",
                 name, len(df), p.stat().st_size, len(self.pending),
                 self.batch_size)
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        from huggingface_hub import CommitOperationAdd, HfApi

        ops = [CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(p))
               for p, repo_path, _ in self.pending]
        api = HfApi()
        for attempt in range(1, 5):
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
                log.warning("commit falhou tentativa=%d err=%s", attempt,
                            msg[:150])
                if attempt == 4:
                    raise
                time.sleep(10 * attempt)
        for p, repo_path, n in self.pending:
            log.info("enviado %s linhas=%d", repo_path, n)
            p.unlink(missing_ok=True)
        self.sent += len(self.pending)
        self.pending = []


def _part_exists(repo, path_in_repo):
    from huggingface_hub import HfApi

    try:
        info = HfApi().get_paths_info(repo_id=repo, paths=[path_in_repo],
                                      repo_type="dataset")
        return bool(info)
    except Exception as e:
        log.warning("checagem de parte falhou path=%s err=%s", path_in_repo,
                    str(e)[:100])
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="max linhas (teste)")
    ap.add_argument("--window", type=int, default=WINDOW,
                    help="linhas por janela; cada janela vira um commit")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
    log.info("inicio mp_train limit=%s window=%d", args.limit, args.window)

    sha = hashlib.sha256((VERSION + "|" + SRC_REPO).encode()).hexdigest()
    up = BatchUploader(args.repo, "parts/" + SOURCE, batch_size=1)

    win = 0
    total = 0
    buf = []
    for part in SRC_PARTS:
        p = hf_hub_download(SRC_REPO, part, repo_type="dataset")
        d = pd.read_parquet(p)
        Path(p).unlink(missing_ok=True)
        log.info("parte %s linhas=%d", part, len(d))
        for i in range(0, len(d), args.window):
            blk = d.iloc[i:i + args.window]
            buf.append(blk)
            n = sum(len(x) for x in buf)
            if n >= args.window:
                chunk = pd.concat(buf, ignore_index=True)
                buf = []
                name = "part-" + format(win, "04d") + ".parquet"
                path_in_repo = "parts/" + SOURCE + "/" + name
                if args.skip_existing and _part_exists(args.repo, path_in_repo):
                    log.info("janela ja existe, pulando %s", name)
                    win += 1
                    continue
                df = finalize(build_rows(chunk), sha)
                if df.empty:
                    log.warning("janela vazia %s", name)
                    win += 1
                    continue
                up.add(df, name)
                total += len(df)
                win += 1
                log.info("janela %d concluida linhas=%d total=%d %.0fs",
                         win, len(df), total, time.monotonic() - t0)
                if args.limit and total >= args.limit:
                    log.info("limite atingido total=%d", total)
                    up.flush()
                    return 0

    if buf:
        chunk = pd.concat(buf, ignore_index=True)
        name = "part-" + format(win, "04d") + ".parquet"
        path_in_repo = "parts/" + SOURCE + "/" + name
        if args.skip_existing and _part_exists(args.repo, path_in_repo):
            log.info("janela ja existe, pulando %s", name)
        else:
            df = finalize(build_rows(chunk), sha)
            if not df.empty:
                up.add(df, name)
                total += len(df)
        win += 1

    up.flush()
    log.info("fim mp_train janelas=%d linhas=%d partes_enviadas=%d em %.0fs",
             win, total, up.sent, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
