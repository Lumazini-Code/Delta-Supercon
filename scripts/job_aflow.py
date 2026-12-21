# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Ingere o AFLOWLIB completo no dataset canonico.

Fonte: AFLUX (https://aflow.org/API/aflux/). Uma requisicao devolve 64 entradas
completas, incluindo as posicoes atomicas fracionarias (positions_fractional) e
os parametros de rede (geometry). A estrutura e reconstruida localmente com
pymatgen, sem baixar CIF: medido 0,0585 s/entrada contra 0,1864 s/entrada
baixando CIF frio, e 64x menos requisicoes — o que importa porque o limite do
servidor e por requisicao, nao por byte.

$paging(0,1) devolve tudo de uma vez, mas responde HTTP 500 quando o resultado e
grande demais (nspecies(3) tem ~3 milhoes de entradas). Por isso a leitura e
sempre paginada, de 64 em 64, e o processamento e em janelas: cada janela vira
um commit, entao uma interrupcao custa no maximo uma janela.

Uso (dentro do Job):
    python job_aflow.py --nspecies 2 --shard 0/4
    python job_aflow.py --nspecies 3 --shard 3/8 --window 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "aflow"
VERSION = "aflowlib-2024"
UA = {"User-Agent": "delta-supercon/0.1 (aflow ingest)"}

AFLUX = "https://aflow.org/API/aflux/"
PAGE_SIZE = 64

# Campos pedidos ao AFLUX. positions_fractional + geometry + species bastam para
# reconstruir a estrutura, o que dispensa baixar o CIF de cada entrada.
# Pearson_symbol_relax derruba a consulta com HTTP 500 quando pedido junto com os
# demais campos; fica de fora (spacegroup_relax ja identifica a simetria).
FIELDS = ("compound,auid,aurl,spacegroup_relax,Egap,"
          "energy_cell,energy_atom,density,volume_cell,"
          "geometry,species,positions_fractional,natoms")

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
log = logging.getLogger("aflow")


def fetch(url, timeout=180, retries=5):
    """GET com backoff: a API do AFLOW rejeita rajadas com DB Fail/Lux Fail."""
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            if body.startswith(b"DB Fail") or body.startswith(b"Lux Fail"):
                raise RuntimeError(body[:80].decode("utf-8", "replace"))
            return body
        except Exception as e:
            last = e
            wait = 10 * attempt
            log.warning("fetch falhou tentativa=%d url=%s err=%s", attempt, url[:90], str(e)[:100])
            time.sleep(wait)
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


def structure_cif(entry):
    """Reconstroi o CIF a partir de geometry + species + positions_fractional.

    O AFLUX entrega os parametros de rede e as coordenadas fracionarias de cada
    atomo, entao a estrutura e montada localmente. Devolve "" quando a entrada
    nao traz posicoes (algumas nao trazem) — a linha entra sem estrutura, como
    ja acontecia quando o CIF dava 404.
    """
    pos = entry.get("positions_fractional")
    geom = entry.get("geometry")
    if not pos or not geom or len(geom) != 6:
        return ""
    try:
        from pymatgen.core import Composition, Lattice, Structure

        a, b, c, al, be, ga = geom
        lat = Lattice.from_parameters(a, b, c, al, be, ga)
        sp = entry.get("species") or []
        if len(sp) != len(pos):
            # species vem como elementos unicos; expandir pela composicao.
            comp = Composition(entry.get("compound") or "")
            sp = [el.symbol for el in comp.elements
                  for _ in range(int(round(comp[el])))]
        if len(sp) != len(pos):
            return ""
        return Structure(lat, sp, pos).to(fmt="cif")
    except Exception:
        return ""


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
    """Acumula partes e envia varias por commit.

    O Hub limita a 256 commits por hora por repositorio. create_commit aceita
    varias operacoes de uma vez, entao o custo vira 1 commit por lote.
    """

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
    """Diz se uma parte ja esta no Hub (retomada de janela interrompida)."""
    from huggingface_hub import HfApi

    try:
        info = HfApi().get_paths_info(repo_id=repo, paths=[path_in_repo], repo_type="dataset")
        return bool(info)
    except Exception as e:
        log.warning("checagem de parte falhou path=%s err=%s", path_in_repo, str(e)[:100])
        return False


def fetch_page(nspecies, page):
    """Baixa uma pagina do AFLUX. page e 1-based; devolve lista de entradas.

    Pagina alem do fim vem vazia (nao com erro), que e como se detecta o fim.
    """
    url = (AFLUX + "?nspecies(" + str(nspecies) + "),$paging(" + str(page)
           + ")," + FIELDS)
    body = fetch(url, timeout=180)
    if not body.strip():
        return []
    try:
        data = json.loads(body)
    except Exception as e:
        log.warning("pagina invalida nspecies=%d page=%d err=%s", nspecies, page, str(e)[:100])
        return []
    return data if isinstance(data, list) else []


def build_rows(entries):
    """Converte entradas do AFLUX em linhas canonicas, sem rede."""
    rows = []
    no_struct = 0
    for e in entries:
        red = reduce_formula(e.get("compound"))
        if not red:
            continue
        cif = structure_cif(e)
        if not cif:
            no_struct += 1
        rows.append({
            "formula_reduced": red,
            "spacegroup": str(e.get("spacegroup_relax") or ""),
            "structure_cif": cif,
            "band_gap": e.get("Egap"),
            "formation_energy": e.get("energy_atom"),
            "source_id": e.get("auid"),
        })
    if no_struct:
        log.warning("entradas sem estrutura reconstruivel: %d/%d", no_struct, len(entries))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nspecies", default="1,2,3", help="lista, ex: 1,2,3")
    ap.add_argument("--shard", default="0/1",
                    help="fatia i/n das PAGINAS de cada nspecies, ex: 0/8")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--window", type=int, default=2000,
                    help="entradas por janela; cada janela vira um commit")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="limite de paginas por nspecies (0 = sem limite)")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    ns = [int(x) for x in args.nspecies.split(",")]
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s (esperado i/n com 0 <= i < n)", args.shard)
        return 2
    log.info("inicio aflow nspecies=%s shard=%d/%d window=%d",
             ns, shard_i, shard_n, args.window)

    uploader = BatchUploader(args.repo, "parts/aflow", batch_size=1)
    total = 0
    skipped = 0
    for n in ns:
        buf = []
        win = 0
        page = 1 + shard_i
        pages_read = 0
        empty_streak = 0
        while True:
            if args.max_pages and pages_read >= args.max_pages:
                log.info("nspecies=%d limite de %d paginas atingido", n, args.max_pages)
                break
            entries = fetch_page(n, page)
            pages_read += 1
            if not entries:
                empty_streak += 1
                # Duas paginas vazias seguidas encerram o nspecies: uma pode ser
                # falha transitoria do servidor, duas indicam fim real.
                if empty_streak >= 2:
                    log.info("nspecies=%d fim na pagina=%d paginas_lidas=%d",
                             n, page, pages_read)
                    break
            else:
                empty_streak = 0
                buf.extend(entries)

            if len(buf) >= args.window:
                name = ("aflow-ns" + str(n) + "-s" + str(shard_i) + "of" + str(shard_n)
                        + "-w" + format(win, "05d") + ".parquet")
                repo_path = "parts/aflow/" + name
                if args.skip_existing and _part_exists(args.repo, repo_path):
                    skipped += 1
                    log.info("janela ja no Hub, pulando %s", name)
                else:
                    df = build_rows(buf)
                    if df.empty:
                        log.warning("nspecies=%d janela=%d sem linhas", n, win)
                    else:
                        for c in NUMERIC_PROPS:
                            if c in df.columns:
                                df[c] = pd.to_numeric(df[c], errors="coerce")
                        df = finalize(df, "aflux-nspecies-" + str(n))
                        uploader.add(df, name)
                        uploader.flush()
                        total += len(df)
                        log.info("progresso nspecies=%d janela=%d linhas=%d total=%d "
                                 "puladas=%d paginas=%d elapsed=%.0fs",
                                 n, win, len(df), total, skipped, pages_read,
                                 time.monotonic() - t0)
                buf = []
                win += 1
            page += shard_n

        # resto da ultima janela
        if buf:
            name = ("aflow-ns" + str(n) + "-s" + str(shard_i) + "of" + str(shard_n)
                    + "-w" + format(win, "05d") + ".parquet")
            repo_path = "parts/aflow/" + name
            if args.skip_existing and _part_exists(args.repo, repo_path):
                skipped += 1
                log.info("janela ja no Hub, pulando %s", name)
            else:
                df = build_rows(buf)
                if not df.empty:
                    for c in NUMERIC_PROPS:
                        if c in df.columns:
                            df[c] = pd.to_numeric(df[c], errors="coerce")
                    df = finalize(df, "aflux-nspecies-" + str(n))
                    uploader.add(df, name)
                    uploader.flush()
                    total += len(df)
                    log.info("progresso nspecies=%d janela=%d (final) linhas=%d total=%d",
                             n, win, len(df), total)
        log.info("nspecies=%d concluido total=%d puladas=%d paginas=%d elapsed=%.0fs",
                 n, total, skipped, pages_read, time.monotonic() - t0)

    uploader.flush()
    log.info("concluido linhas=%d partes=%d puladas=%d em %.0fs",
             total, uploader.sent, skipped, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
