# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
#   "lmdb",
#   "numpy",
# ]
# ///
"""Ingere o OMat24 (Meta FAIR) no dataset canonico do Delta-SuperCon.

Fonte: `dl.fbaipublicfiles.com`, NAO o Hub. O repo `facebook/OMAT24` no
Hugging Face so tem README e references/ — os dados moram no CDN da Meta e o
proprio README diz "we hope to move our datasets to the Hugging Face Hub in the
near future". Portanto este script baixa por HTTPS, como o `job_gnome.py`.

Formato: ASE LMDB (`.aselmdb`), nao Parquet. Cada entrada e um JSON
zlib-comprimido com:

    numbers / positions / cell / pbc   estrutura (arrays serializados)
    energy                             energia total (eV)
    forces                             forcas (eV/A), N x 3
    stress                             tensao (eV/A^3), 6 componentes Voigt
    data.composition_reduced           formula reduzida, ex "Ta1 Cu1 Re1"
    data.energy_corrected_mp2020       energia com correcao MP2020
    data.prototype_label               prototipo, ex "ABC_aP3_1_a_a_a:Cu-Re-Ta"
    data.sid / parent_id               identificadores da Meta
    data.calc_id                       subdataset de origem
    data.task_type                     "Structure Optimization" etc.

Mapeamento para o canonico:
    formula_reduced   <- data.composition_reduced (via pymatgen)
    structure_cif     <- montada de numbers/positions/cell com pymatgen
    formation_energy  <- data.energy_corrected_mp2020 / n_atoms
    source            <- "omat24"
    source_id         <- data.sid

O OMat24 NAO tem band_gap, e_above_hull, Debye nem Tc: e um dataset de
energia/forcas/tensao para MLIP. Entra como fonte de estrutura + energia de
formacao, e o resto fica ausente (o gate reporta isso).

Escala: o split de 1M (`omat24_1M_251210.tar.gz`, 2,27 GB) tem 1.009.850
linhas em 11 subdatasets. O train completo tem 110 M+ e nao cabe em um Job.

Uso (dentro do Job):
    python job_omat24.py --limit 5000
    python job_omat24.py --window 20000
    python job_omat24.py --shard 0/8 --skip-existing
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
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "omat24"
VERSION = "omat24-1M-251210"
UA = {"User-Agent": "delta-supercon/0.1 (omat24 ingest)"}

BASE = "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/"
# Split de 1M: 2,27 GB, 1.009.850 linhas em 11 subdatasets. E o desenhado para
# iterar antes de encarar o train completo (110 M+).
URL_1M = BASE + "251210/omat24_1M_251210.tar.gz"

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
    "spacegroup", "structure_cif", "has_cif", "family", "label_state", "Tc_K",
    "Tc_std", "n_measurements", "Tc_censoring_L", "pressure_GPa",
    "pressure_state", "DOS_EF", "lambda", "omega_log", "debye_T",
    "e_above_hull", "band_gap", "missingness_mask", "quality_tier", "tc_flags",
    "n_structures", "split", "family_holdout", "also_in", "formation_energy",
    "bulk_modulus", "shear_modulus", "eps_static", "magmom", "phonon_freq",
    "prop_sources",
]
HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[xX](?![a-z])")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("omat24")


def ctx(**kw):
    return {"ctx": kw}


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


def decode_entry(val):
    """Descomprime e decodifica uma entrada do ASE LMDB.

    O ASE grava JSON com zlib. As arrays vem como
    {"__ndarray__": [shape, dtype, lista_achatada]}.

    Devolve None para as chaves de controle do ASE DB, que nao sao entradas:
    `nextid` guarda um int (o contador de ids) e decodifica para um escalar, nao
    para um dict. Tratar isso como entrada derruba o Job com
    `AttributeError: 'int' object has no attribute 'get'`.
    """
    d = json.loads(zlib.decompress(val))
    return d if isinstance(d, dict) else None


def ndarray(d):
    """Reconstroi um numpy array do formato __ndarray__ do ASE."""
    if not isinstance(d, dict) or "__ndarray__" not in d:
        return None
    shape, dtype, flat = d["__ndarray__"]
    return np.array(flat, dtype=dtype).reshape(shape)


# O prototype_label carrega o grupo espacial real, ex:
#   "ABC_aP3_1_a_a_a:Cu-Re-Ta"        -> 1
#   "AB8C2D_tI24_82_a_2g_bc_d:..."    -> 82
#   "AB2C_cF16_225_a_c_b:..."         -> 225
# A estrutura gravada esta sempre em P1 (o ASE nao aplica simetria), entao
# get_space_group_info() devolve 1 para tudo e nao serve. O label e a fonte.
_SG_RE = re.compile(r"^[A-Za-z0-9]+_[a-zA-Z]{1,2}\d+_(\d+)_")


def spacegroup_from_label(label):
    if not isinstance(label, str):
        return ""
    m = _SG_RE.match(label)
    return m.group(1) if m else ""


def structure_cif(entry):
    """Monta o CIF a partir de numbers/positions/cell da entrada."""
    try:
        from pymatgen.core import Lattice, Structure
        from pymatgen.core.periodic_table import Element

        cell = ndarray(entry.get("cell"))
        pos = ndarray(entry.get("positions"))
        nums = ndarray(entry.get("numbers"))
        if cell is None or pos is None or nums is None:
            return "", ""
        lat = Lattice(cell)
        species = [Element.from_Z(int(z)).symbol for z in nums]
        st = Structure(lat, species, pos, coords_are_cartesian=True)
        return st.to(fmt="cif"), ""
    except Exception as e:
        log.debug("cif falhou: %s", str(e)[:120])
        return "", ""


def fetch(url, timeout=1800):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def iter_entries(url, limit=None, shard=(0, 1), skip=0):
    """Percorre o tar.gz em streaming, devolvendo (subdataset, key, entry).

    O tar tem um .aselmdb por subdataset. Baixar 2,27 GB inteiro e descompactar
    em streaming mantem a memoria constante: cada entrada e lida, convertida e
    descartada. O shard fatia por indice GLOBAL (nao por bloco contiguo), para
    que cada shard pegue entradas espalhadas em vez de um subdataset so.
    """
    import lmdb
    import tempfile

    shard_i, shard_n = shard
    t0 = time.monotonic()
    log.info("baixando %s", url)
    raw = fetch(url)
    log.info("baixado bytes=%d em %.0fs", len(raw), time.monotonic() - t0)

    gz = io.BytesIO(raw)
    tf = tarfile.open(fileobj=gz, mode="r|gz")
    seen = 0
    emitted = 0
    tmpdir = Path(tempfile.mkdtemp(prefix="omat24-"))

    for member in tf:
        if not member.name.endswith(".aselmdb"):
            continue
        sub = Path(member.name).parent.name
        log.info("subdataset=%s bytes=%d", sub, member.size)
        # O LMDB precisa de arquivo em disco (nao le de stream).
        p = tmpdir / (sub + ".aselmdb")
        f = tf.extractfile(member)
        with p.open("wb") as fh:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                fh.write(b)
        env = lmdb.open(str(p), readonly=True, lock=False, subdir=False,
                        readahead=False, max_readers=1)
        with env.begin() as txn:
            cur = txn.cursor()
            for k, v in cur:
                if seen % shard_n != shard_i:
                    seen += 1
                    continue
                seen += 1
                # Retomada: as primeiras `skip` entradas ja viraram parte no
                # Hub. Pular aqui evita decodificar (zlib + json) o que ja foi
                # feito — na retomada do split de 1M sao 500 mil entradas,
                # ~19 min de decodificacao pura.
                if emitted < skip:
                    emitted += 1
                    continue
                try:
                    entry = decode_entry(v)
                except Exception as e:
                    log.warning("entrada ilegivel sub=%s key=%s err=%s",
                                sub, k, str(e)[:100])
                    continue
                if entry is None:
                    # Chave de controle do ASE DB (nextid), nao uma estrutura.
                    continue
                yield sub, k.decode(errors="replace"), entry
                emitted += 1
                if limit and emitted >= limit:
                    log.info("limite atingido emitted=%d", emitted)
                    env.close()
                    p.unlink(missing_ok=True)
                    return
        env.close()
        p.unlink(missing_ok=True)
        log.info("subdataset concluido sub=%s lidas=%d emitidas=%d",
                 sub, seen, emitted)
    log.info("tar concluido lidas=%d emitidas=%d em %.0fs",
             seen, emitted, time.monotonic() - t0)


def build_rows(entries):
    rows = []
    no_cif = 0
    for sub, key, e in entries:
        if not isinstance(e, dict):
            continue
        data = e.get("data") or {}
        red = reduce_formula(data.get("composition_reduced"))
        if not red:
            continue
        cif, _ = structure_cif(e)
        # Grupo espacial: usa o PARENT, nao o relaxado. Medido em 3.000
        # entradas: o label relaxado e 81% P1 (2418/3000) porque a estrutura
        # gravada perdeu a simetria; o parent tem 109 grupos distintos e
        # descreve o material. Fallback para o relaxado quando nao ha parent.
        sg = (spacegroup_from_label(data.get("parent_prototype_label"))
              or spacegroup_from_label(data.get("prototype_label")))
        if not cif:
            no_cif += 1
        nums = ndarray(e.get("numbers"))
        n_atoms = int(len(nums)) if nums is not None else 0
        e_corr = data.get("energy_corrected_mp2020")
        e_tot = e.get("energy")
        # Energia de formacao por atomo: a corrigida MP2020 e a comparavel entre
        # compostos; a total nao e. Sem n_atoms nao da para normalizar.
        fe = None
        if n_atoms and isinstance(e_corr, (int, float)):
            fe = float(e_corr) / n_atoms
        rows.append({
            "formula_reduced": red,
            "spacegroup": sg,
            "structure_cif": cif,
            "formation_energy": fe,
            "source_id": data.get("sid") or key,
            "subdataset": sub,
            "task_type": data.get("task_type") or "",
            "prototype_label": data.get("prototype_label") or "",
            "energy_total": e_tot,
            "n_atoms": n_atoms,
        })
    if no_cif:
        log.warning("linhas sem estrutura: %d/%d", no_cif, len(rows))
    return pd.DataFrame(rows)


def empty_frame(n):
    df = pd.DataFrame(index=range(n))
    numeric = NUMERIC_PROPS | {"Tc_K", "Tc_std", "Tc_censoring_L", "pressure_GPa",
                               "n_measurements", "n_structures", "missingness_mask"}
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
        info = HfApi().get_paths_info(repo_id=repo, paths=[path_in_repo],
                                      repo_type="dataset")
        return bool(info)
    except Exception as e:
        log.warning("checagem de parte falhou path=%s err=%s",
                    path_in_repo, str(e)[:100])
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="max entradas (teste)")
    ap.add_argument("--window", type=int, default=20000,
                    help="linhas por janela; cada janela vira um commit")
    ap.add_argument("--shard", default="0/1",
                    help="fatia i/n das entradas, ex: 0/8")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--no-cif", action="store_true",
                    help="nao monta o CIF (so metadados)")
    ap.add_argument("--url", default=URL_1M)
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s", args.shard)
        return 2
    log.info("inicio omat24 limit=%s window=%d shard=%d/%d cif=%s url=%s",
             args.limit, args.window, shard_i, shard_n, not args.no_cif, args.url)

    sha = hashlib.sha256((VERSION + "|" + args.url).encode()).hexdigest()
    up = BatchUploader(args.repo, "parts/" + SOURCE, batch_size=1)

    # Retomada: quantas entradas ja viraram parte no Hub. Cada parte tem
    # `window` linhas, exceto a ultima; o total de linhas ja gravadas da o
    # ponto de retomada. Sem isso a retomada decodifica tudo de novo.
    skip = 0
    win = 0
    if args.skip_existing:
        from huggingface_hub import HfApi
        try:
            # dataset_info() nao aceita repo_type (ja e dataset por definicao);
            # passar o kwarg levanta TypeError e o skip cai para zero.
            info = HfApi().dataset_info(args.repo, files_metadata=True)
            names = sorted(f.rfilename for f in info.siblings
                           if f.rfilename.startswith("parts/" + SOURCE + "/")
                           and f.rfilename.endswith(".parquet"))
            skip = len(names) * args.window
            # A numeracao continua de onde parou: comecar do zero sobrescreveria
            # part-0000 e as demais ja enviadas.
            win = len(names)
            log.info("retomada: %d partes no Hub -> pula %d entradas, "
                     "proxima janela=%d", len(names), skip, win)
        except Exception as e:
            log.warning("nao consegui contar as partes: %s", str(e)[:120])

    buf = []
    total = 0
    for sub, key, entry in iter_entries(args.url, limit=args.limit,
                                        shard=(shard_i, shard_n), skip=skip):
        buf.append((sub, key, entry))
        if len(buf) >= args.window:
            name = "part-" + format(win, "04d") + ".parquet"
            path_in_repo = "parts/" + SOURCE + "/" + name
            # A checagem vem ANTES de montar o frame: numa retomada, as janelas
            # ja enviadas sao puladas sem pagar build_rows/finalize (que e o
            # custo dominante do loop, ~1 s por janela de 20 mil linhas).
            if args.skip_existing and _part_exists(args.repo, path_in_repo):
                log.info("janela ja existe, pulando %s", name)
                win += 1
                buf = []
                continue
            df = finalize(build_rows(buf), sha)
            up.add(df, name)
            total += len(df)
            win += 1
            log.info("janela %d concluida linhas=%d total=%d %.0fs",
                     win, len(df), total, time.monotonic() - t0)
            buf = []

    if buf:
        name = "part-" + format(win, "04d") + ".parquet"
        path_in_repo = "parts/" + SOURCE + "/" + name
        if args.skip_existing and _part_exists(args.repo, path_in_repo):
            log.info("janela ja existe, pulando %s", name)
        else:
            df = finalize(build_rows(buf), sha)
            up.add(df, name)
            total += len(df)
        win += 1

    up.flush()
    log.info("fim omat24 janelas=%d linhas=%d partes_enviadas=%d em %.0fs",
             win, total, up.sent, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
