# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Ingere o NOMAD (nomad-lab.eu) no dataset canonico.

Fonte: API v1 em https://nomad-lab.eu/prod/v1/api/v1, autenticada por Bearer
token (PAT da conta, lido de NOMAD_TOKEN).

O que o NOMAD tem que nos NAO temos (medido 2026-12-25, 19.448.150 entradas):
  electronic.dos_electronic_new        6.011.754  DOS eletronico (versao nova)
  electronic.dos_electronic            4.331.310  DOS eletronico (antiga)
  electronic.band_gap.value            6.308.310  gap de banda
  electronic.band_structure_electronic   461.783  estrutura de bandas
  geometry_optimization.final_energy_difference 1.309.389
  geometry_optimization.final_force_maximum     1.208.374
  structures.structure_original.n_sites 12.234.805
  structures.structure_original.cell_volume 9.421.223
  mechanical.bulk_modulus.value              120
  mechanical.shear_modulus.value             117

NAO existe no NOMAD: supercondutividade (Tc), lambda, omega_log, debye_T.
O NOMAD nao resolve o gargalo central (161 Tc com CIF).

Armadilhas da API (medidas):
  - convencao de formula ALFABETICA (BaO3Ti, ClNa, B2Mg), nao Hill;
  - query com nested/prefix da 500 RecursionError (bug do NOMAD);
  - AND entre SECOES diferentes falha em silencio: band_gap + n_sites devolve
    3 em vez de ~6 M. AND dentro da MESMA secao funciona (band_gap + dos_new
    = 5,96 M). Por isso o ingest faz UMA PASSADA POR SECAO;
  - /entries/query so devolve os VALORES das quantidades que estao na query;
  - required.include so aceita doc quantities e NAO traz secoes repeats=True
    (band_gap.value e uma delas) -- usar required.exclude;
  - required.exclude corta o payload de 33,5 KB para 8,7 KB por entrada;
  - quantidade inteira (n_sites) nao aceita gt com float (-1e30 da 400):
    usar gt 0;
  - energy_fermi NAO e searchable (0 resultados em search-quantities);
  - posicoes atomicas e lattice_vectors NAO sao searchable: so o archive tem
    (/entries/archive/query, ~2 MB por entrada, rate-limited a 1 conexao/5 s);
  - /entries/export esta quebrado (devolve 1 byte) e tem limite de 100k.

Desenho do ingest:
  Uma passada por SECAO (PASSES). Cada passada pagina /entries/query com
  page_size 1000 e required.exclude, agrega por formula (o canonical e uma
  linha por formula: entre as entradas da mesma formula vence a de maior
  contagem de propriedades preenchidas) e grava
  parts/nomad/part-<secao>-sNN-XXXX.parquet. Cada janela vira um commit no Hub;
  --skip-existing retoma.

Uso (dentro do Job):
    python job_nomad.py --window 20000 --shard 0/4
    python job_nomad.py --limit 2000 --sections electronic
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("nomad")

BASE = "https://nomad-lab.eu/prod/v1/api/v1"
REPO = "Lumazini-Code/delta-supercon"
SOURCE = "nomad"
EV_TO_J = 1.602176634e-19

# secao -> {nome: (quantidade, tipo)}. O AND so funciona dentro da mesma secao.
PASSES = {
    "electronic": {
        "band_gap": ("results.properties.electronic.band_gap.value", "float"),
        "dos_band_gap": ("results.properties.electronic.dos_electronic_new.data.band_gap.value", "float"),
        "dos_band_gap_old": ("results.properties.electronic.dos_electronic.band_gap.value", "float"),
        "band_structure_gap": ("results.properties.electronic.band_structure_electronic.band_gap.value", "float"),
    },
    "structure": {
        "n_sites": ("results.properties.structures.structure_original.n_sites", "int"),
        "cell_volume": ("results.properties.structures.structure_original.cell_volume", "float"),
    },
    "geometry": {
        "final_energy_difference": ("results.properties.geometry_optimization.final_energy_difference", "float"),
        "final_force_maximum": ("results.properties.geometry_optimization.final_force_maximum", "float"),
    },
    "mechanical": {
        "bulk_modulus": ("results.properties.mechanical.bulk_modulus.value", "float"),
        "shear_modulus": ("results.properties.mechanical.shear_modulus.value", "float"),
    },
}

EXCLUDE = [
    "quantities", "files", "writers", "viewers", "authors", "references",
    "datasets", "text_search_contents", "n_quantities", "nomad_version",
    "nomad_commit", "processing_errors", "parser_name", "calc_id",
    "upload_name", "upload_create_time", "publish_time",
    "last_processing_time", "entry_create_time", "entry_name", "mainfile",
    "main_author", "with_embargo", "domain", "comment", "entry_type",
    "sections", "processed", "viewer_groups", "writer_groups", "upload_id",
]


def post(path, payload, token, timeout=300):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def reduce_formula(formula):
    """Formula do NOMAD (alfabetica: BaO3Ti) -> reduced_formula do pymatgen.

    O canonical usa Composition(...).reduced_formula (BaTiO3, com parenteses
    quando ha grupos). Sem converter, o merge nao casa as formulas.
    """
    if not isinstance(formula, str):
        return None
    f = formula.strip()
    if not f:
        return None
    try:
        from pymatgen.core import Composition
        comp = Composition(f)
        if not comp or any(a <= 0 for a in comp.values()):
            return None
        return comp.reduced_formula
    except Exception:
        return None


def _mean_j(vals):
    """Media de uma lista de {value} em Joules -> eV."""
    xs = [x.get("value") for x in (vals or [])
          if isinstance(x, dict) and x.get("value") is not None]
    if not xs:
        return None
    return float(np.mean(xs)) / EV_TO_J


def parse_entry(e):
    """Entrada do /entries/query -> linha do canonico."""
    r = e.get("results", {}) or {}
    mat = r.get("material", {}) or {}
    props = r.get("properties", {}) or {}
    meth = r.get("method", {}) or {}
    sim = meth.get("simulation", {}) or {}
    dft = sim.get("dft", {}) or {}

    # celula: results.material.topology[0].cell (a,b,c em m; angulos em rad)
    topo = mat.get("topology") or []
    cell = {}
    for t in topo:
        if t.get("label") == "original":
            cell = t.get("cell") or {}
            break
    if not cell and topo:
        cell = (topo[0] or {}).get("cell") or {}

    el = props.get("electronic", {}) or {}
    mech = props.get("mechanical", {}) or {}
    geo = props.get("geometry_optimization", {}) or {}
    st = props.get("structures", {}) or {}
    so = st.get("structure_original", {}) or {}
    sym = mat.get("symmetry", {}) or {}

    bg = _mean_j(el.get("band_gap"))
    dos_bg = None
    dn = el.get("dos_electronic_new") or []
    if isinstance(dn, list) and dn:
        data = (dn[0] or {}).get("data") or []
        if data:
            dos_bg = _mean_j((data[0] or {}).get("band_gap"))
    dos_old = _mean_j((el.get("dos_electronic") or {}).get("band_gap")
                      if isinstance(el.get("dos_electronic"), dict) else None)
    bs = _mean_j((el.get("band_structure_electronic") or {}).get("band_gap")
                 if isinstance(el.get("band_structure_electronic"), dict) else None)

    return {
        "entry_id": e.get("entry_id"),
        "formula_reduced": reduce_formula(
            mat.get("chemical_formula_reduced")) or "",
        "formula_nomad": mat.get("chemical_formula_reduced") or "",
        "formula_hill": mat.get("chemical_formula_hill") or "",
        "spacegroup": str(sym.get("space_group_number") or ""),
        "crystal_system": sym.get("crystal_system") or "",
        "point_group": sym.get("point_group") or "",
        "bravais_lattice": sym.get("bravais_lattice") or "",
        "n_sites": so.get("n_sites"),
        "cell_volume": so.get("cell_volume"),
        "cell_a": cell.get("a"), "cell_b": cell.get("b"),
        "cell_c": cell.get("c"),
        "cell_alpha": cell.get("alpha"), "cell_beta": cell.get("beta"),
        "cell_gamma": cell.get("gamma"),
        "band_gap": bg,
        "dos_band_gap": dos_bg,
        "dos_band_gap_old": dos_old,
        "band_structure_gap": bs,
        "bulk_modulus": _get(mech, "bulk_modulus", "value"),
        "shear_modulus": _get(mech, "shear_modulus", "value"),
        "final_energy_difference": geo.get("final_energy_difference"),
        "final_force_maximum": geo.get("final_force_maximum"),
        "program_name": sim.get("program_name") or "",
        "xc_functional": ",".join(dft.get("xc_functional_names") or []),
        "available_properties": ",".join(
            props.get("available_properties") or []),
        "origin": e.get("origin") or "",
        "source": SOURCE,
    }


def fetch_page(token, query, page_after=None, page_size=1000):
    payload = {"query": query,
               "pagination": {"page_size": page_size},
               "required": {"exclude": EXCLUDE}}
    if page_after:
        payload["pagination"]["page_after_value"] = page_after
    return post("/entries/query", payload, token)


def aggregate_by_formula(rows):
    """Uma linha por formula: vence a entrada com mais propriedades preenchidas.

    O canonical e uma linha por formula (o gate exige formula_duplicada = 0).
    """
    best = {}
    for r in rows:
        f = r.get("formula_reduced") or ""
        if not f:
            continue
        n = sum(1 for k, v in r.items()
                if v is not None and v != "" and not (isinstance(v, float)
                                                      and np.isnan(v)))
        cur = best.get(f)
        if cur is None or n > cur[0]:
            best[f] = (n, r)
    return [v[1] for v in best.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=20000)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--sections", default="",
                    help="lista separada por virgula; vazio = todas")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    token = os.environ.get("NOMAD_TOKEN")
    if not token:
        log.error("NOMAD_TOKEN nao definido")
        return 2
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s", args.shard)
        return 2

    sections = ([s.strip() for s in args.sections.split(",") if s.strip()]
                if args.sections else list(PASSES))
    for s in sections:
        if s not in PASSES:
            log.error("secao desconhecida: %s", s)
            return 2

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    have = set()
    try:
        have = set(f for f in api.list_repo_files(args.repo, repo_type="dataset")
                   if f.startswith("parts/" + SOURCE + "/"))
    except Exception as e:
        log.warning("list_repo_files falhou: %s", str(e)[:120])

    t0 = time.monotonic()
    log.info("inicio nomad shard=%d/%d window=%d sections=%s",
             shard_i, shard_n, args.window, sections)

    for sec in sections:
        spec = PASSES[sec]
        # query: OR dentro da mesma secao. O AND entre secoes falha em
        # silencio (band_gap + n_sites = 3) e o AND das 4 quantidades da
        # secao electronic da 0 (exige todas presentes). O OR da 6,72 M.
        query = {"or": [{q: {"gt": 0 if typ == "int" else -1e30}}
                        for name, (q, typ) in spec.items()]}

        buf, n_rows, win = [], 0, 0
        page_after, page_i, total = None, 0, None

        def flush():
            nonlocal buf, win
            if not buf:
                return
            agg = aggregate_by_formula(buf)
            name = "part-%s-s%02d-%04d.parquet" % (sec, shard_i, win)
            path_in_repo = "parts/" + SOURCE + "/" + name
            if args.skip_existing and path_in_repo in have:
                log.info("janela %s ja existe, pulando", name)
            else:
                df = pd.DataFrame(agg)
                p = "/tmp/" + name
                df.to_parquet(p, index=False, compression="zstd")
                api.upload_file(path_or_fileobj=p, path_in_repo=path_in_repo,
                                repo_id=args.repo, repo_type="dataset",
                                commit_message="ingest nomad " + name)
                log.info("parte %s linhas=%d (de %d entradas) enviada",
                         name, len(df), len(buf))
            buf = []
            win += 1

        while True:
            try:
                d = fetch_page(token, query, page_after, args.page_size)
            except urllib.error.HTTPError as e:
                log.error("HTTP %s sec=%s pagina=%d: %s", e.code, sec,
                          page_i, e.read().decode()[:200])
                break
            if total is None:
                total = d["pagination"]["total"]
                log.info("sec=%s total=%d", sec, total)
            data = d.get("data") or []
            if not data:
                break
            if page_i % shard_n == shard_i:
                for e in data:
                    buf.append(parse_entry(e))
                    n_rows += 1
                    if len(buf) >= args.window:
                        flush()
                        if args.limit and n_rows >= args.limit:
                            break
            page_i += 1
            page_after = d["pagination"].get("next_page_after_value")
            if page_i % 10 == 0:
                log.info("sec=%s pagina=%d linhas=%d janelas=%d %.0fs",
                         sec, page_i, n_rows, win, time.monotonic() - t0)
            if args.limit and n_rows >= args.limit:
                break
            if not page_after:
                break
        flush()
        log.info("sec=%s concluida linhas=%d janelas=%d", sec, n_rows, win)

    log.info("concluido em %.0fs", time.monotonic() - t0)


if __name__ == "__main__":
    sys.exit(main())
