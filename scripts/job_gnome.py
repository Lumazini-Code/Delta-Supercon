# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Ingere o GNoME (DeepMind) no dataset canonico.

Fonte: bucket publico do Google Cloud Storage, acessivel por HTTPS sem
autenticacao (nao precisa de gcloud nem de conta):

    https://storage.googleapis.com/gdm_materials_discovery/gnome_data/...

Arquivos relevantes:

    stable_materials_summary.csv   144 MB  metadados de ~381 mil estruturas estaveis
    stable_materials_r2scan.csv     21 MB  mesmo conjunto com energia r2SCAN
    by_id.zip                      434 MB  estruturas (CIF) indexadas por MaterialId
    by_reduced_formula.zip         450 MB  idem, por formula reduzida
    by_composition.zip             447 MB  idem, por composicao
    external_data/*.csv            8,5 MB  MP e OQMD para a convex hull

O digest usa o summary como fonte de metadados e o by_id.zip para as estruturas.
O zip tem 434 MB e ~381 mil entradas: baixar inteiro e descompactar em streaming
mantem a memoria constante, porque cada CIF e processado e descartado.

Colunas do summary (23): Composition, MaterialId, Reduced Formula, Elements,
NSites, Volume, Density, Point Group, Space Group, Space Group Number, Crystal
System, Uncorrected Energy, Corrected Energy, Formation Energy Per Atom,
Decomposition Energy Per Atom, Dimensionality Cheon, Bandgap, Is Train,
Decomposition Energy Per Atom All/Relative/MP/MP OQMD, Data Directory.

Mapeamento para o canonico:
    formula_reduced      <- Reduced Formula
    spacegroup           <- Space Group Number
    structure_cif        <- by_id.zip
    band_gap             <- Bandgap
    formation_energy     <- Formation Energy Per Atom
    e_above_hull         <- Decomposition Energy Per Atom (distancia a convex hull)
    source               <- "gnome"

Uso (dentro do Job):
    python job_gnome.py --limit 5000
    python job_gnome.py --window 20000
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "gnome"
VERSION = "gnome-2024-08-21"
UA = {"User-Agent": "delta-supercon/0.1 (gnome ingest)"}

BUCKET = "https://storage.googleapis.com/gdm_materials_discovery/"
SUMMARY = BUCKET + "gnome_data/stable_materials_summary.csv"
BY_ID = BUCKET + "gnome_data/by_id.zip"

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
log = logging.getLogger("gnome")


def fetch(url, timeout=600, retries=5):
    """GET com backoff. O GCS e estavel, mas a rede do Job nao e."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            log.warning("fetch falhou tentativa=%d url=%s err=%s",
                        attempt, url[:90], str(e)[:100])
            time.sleep(10 * attempt)
    raise RuntimeError("fetch esgotou tentativas: " + str(last)[:150])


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
                log.warning("commit falhou tentativa=%d err=%s", attempt, msg[:150])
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
        info = HfApi().get_paths_info(repo_id=repo, paths=[path_in_repo], repo_type="dataset")
        return bool(info)
    except Exception as e:
        log.warning("checagem de parte falhou path=%s err=%s", path_in_repo, str(e)[:100])
        return False


def load_summary(limit=None):
    """Baixa o summary e devolve o DataFrame com as colunas que usamos."""
    t0 = time.monotonic()
    log.info("baixando summary %s", SUMMARY)
    raw = fetch(SUMMARY)
    log.info("summary bytes=%d em %.0fs", len(raw), time.monotonic() - t0)
    df = pd.read_csv(io.BytesIO(raw))
    log.info("summary linhas=%d colunas=%d", len(df), len(df.columns))
    if limit:
        df = df.head(limit)
        log.info("limitado a %d linhas", len(df))
    return df


def iter_structures(ids_wanted):
    """Percorre o by_id.zip em streaming, devolvendo (material_id, cif).

    O zip tem 434 MB e ~381 mil entradas. Baixar inteiro e descompactar em
    streaming mantem a memoria constante: cada CIF e lido, usado e descartado.
    """
    t0 = time.monotonic()
    log.info("baixando by_id.zip %s", BY_ID)
    raw = fetch(BY_ID, timeout=1800)
    log.info("by_id bytes=%d em %.0fs", len(raw), time.monotonic() - t0)
    z = zipfile.ZipFile(io.BytesIO(raw))
    names = [n for n in z.namelist() if n.lower().endswith(".cif")]
    log.info("entradas cif no zip=%d", len(names))
    found = 0
    for i, n in enumerate(names):
        mid = Path(n).stem
        if ids_wanted is not None and mid not in ids_wanted:
            continue
        try:
            with z.open(n) as f:
                cif = f.read().decode("utf-8", "replace")
        except Exception as e:
            log.warning("cif falhou %s err=%s", n, str(e)[:100])
            continue
        found += 1
        yield mid, cif
        if (i + 1) % 20000 == 0:
            log.info("zip: %d/%d lidos, %d casados, %.0fs",
                     i + 1, len(names), found, time.monotonic() - t0)


def build_rows(summary, cifs):
    """Junta metadados do summary com os CIFs do zip."""
    rows = []
    no_struct = 0
    for _, r in summary.iterrows():
        mid = str(r.get("MaterialId") or "").strip()
        red = reduce_formula(r.get("Reduced Formula"))
        if not red:
            continue
        cif = cifs.get(mid, "")
        if not cif:
            no_struct += 1
        sg = r.get("Space Group Number")
        rows.append({
            "formula_reduced": red,
            "spacegroup": "" if pd.isna(sg) else str(int(sg)),
            "structure_cif": cif,
            "band_gap": r.get("Bandgap"),
            "formation_energy": r.get("Formation Energy Per Atom"),
            "e_above_hull": r.get("Decomposition Energy Per Atom"),
            "source_id": mid,
        })
    if no_struct:
        log.warning("linhas sem estrutura: %d/%d", no_struct, len(summary))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="max linhas do summary (teste)")
    ap.add_argument("--window", type=int, default=20000,
                    help="linhas por janela; cada janela vira um commit")
    ap.add_argument("--shard", default="0/1",
                    help="fatia i/n das linhas do summary, ex: 0/8")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--no-cif", action="store_true",
                    help="nao baixa o by_id.zip (so metadados)")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s", args.shard)
        return 2
    log.info("inicio gnome limit=%s window=%d shard=%d/%d cif=%s",
             args.limit, args.window, shard_i, shard_n, not args.no_cif)

    summary = load_summary(args.limit)
    if shard_n > 1:
        summary = summary.iloc[shard_i::shard_n].reset_index(drop=True)
        log.info("shard %d/%d: %d linhas", shard_i, shard_n, len(summary))

    cifs = {}
    if not args.no_cif:
        wanted = set(summary["MaterialId"].astype(str).str.strip())
        log.info("procurando %d estruturas no zip", len(wanted))
        for mid, cif in iter_structures(wanted):
            cifs[mid] = cif
        log.info("estruturas casadas=%d de %d", len(cifs), len(wanted))

    uploader = BatchUploader(args.repo, "parts/gnome", batch_size=1)
    total = 0
    skipped = 0
    n_win = (len(summary) + args.window - 1) // args.window
    log.info("janelas=%d window=%d", n_win, args.window)
    for w in range(n_win):
        name = ("gnome-s" + str(shard_i) + "of" + str(shard_n)
                + "-w" + format(w, "05d") + ".parquet")
        repo_path = "parts/gnome/" + name
        if args.skip_existing and _part_exists(args.repo, repo_path):
            skipped += 1
            log.info("janela ja no Hub, pulando %s", name)
            continue
        win = summary.iloc[w * args.window:(w + 1) * args.window]
        df = build_rows(win, cifs)
        if df.empty:
            log.warning("janela=%d sem linhas", w)
            continue
        for c in NUMERIC_PROPS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = finalize(df, "gnome-gcs-2024-08-21")
        uploader.add(df, name)
        uploader.flush()
        total += len(df)
        log.info("progresso janela=%d/%d linhas=%d total=%d puladas=%d elapsed=%.0fs",
                 w + 1, n_win, len(df), total, skipped, time.monotonic() - t0)

    uploader.flush()
    log.info("concluido linhas=%d partes=%d puladas=%d em %.0fs",
             total, uploader.sent, skipped, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
