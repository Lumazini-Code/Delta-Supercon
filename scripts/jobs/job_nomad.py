# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy", "pymatgen"]
# ///
"""Ingere o NOMAD (nomad-lab.eu) no dataset canonico.

Fonte: API v1 em https://nomad-lab.eu/prod/v1/api/v1, autenticada por Bearer
token (PAT da conta, lido de NOMAD_TOKEN).

O que o NOMAD tem que nos NAO temos (medido 2026-12-25, 19.448.150 entradas):
  electronic.band_gap.value            6.308.310  gap de banda
  electronic.dos_electronic_new        6.011.754  DOS eletronico (versao nova)
  electronic.dos_electronic            4.331.310  DOS eletronico (antiga)
  electronic.band_structure_electronic   461.783  estrutura de bandas
  geometry_optimization.final_energy_difference 9.306.437
  geometry_optimization.final_force_maximum     1.208.374
  structures.structure_original.n_sites 12.234.805
  structures.structure_original.cell_volume 9.421.223
  mechanical.bulk_modulus.value              120
  mechanical.shear_modulus.value             117

NAO existe no NOMAD: supercondutividade (Tc), lambda, omega_log, debye_T.
O NOMAD nao resolve o gargalo central (161 Tc com CIF).

Armadilhas da API (medidas):
  - convencao de formula ALFABETICA (BaO3Ti, ClNa, B2Mg), nao Hill; o canonical
    usa reduced_formula do pymatgen (BaTiO3) -- reduce_formula() converte;
  - query com nested/prefix da 500 RecursionError (bug do NOMAD);
  - AND entre secoes falha em silencio para a secao structures
    (band_gap + n_sites = 3 em vez de ~6 M), mas FUNCIONA para
    results.material.symmetry.crystal_system / elements / n_elements /
    program_name. Por isso a particao usa crystal_system;
  - /entries/query so devolve os VALORES das quantidades que estao na query:
    uma passada por secao;
  - required.include so aceita doc quantities e NAO traz secoes repeats=True
    (band_gap.value e uma delas) -- usar required.exclude (33,5 KB -> 8,7 KB);
  - quantidade inteira (n_sites) nao aceita gt com float (-1e30 da 400): gt 0;
  - energy_fermi NAO e searchable; posicoes atomicas e lattice_vectors NAO sao
    searchable (so o archive, 2 MB/entrada, rate-limited 1 req/5 s);
  - paginacao por page e limitada a 10.000 entradas -- usar page_after_value;
  - /entries/export esta quebrado (devolve 1 byte) e tem limite de 100k;
  - cardinality nao e implementado (500 NotImplementedError);
  - 32 threads simultaneas dao 503; 8-16 threads sustentam ~300 entradas/s.

Desenho do ingest:
  Particao por crystal_system (7 valores + bucket sem sistema) x secao. Cada
  particao pagina /entries/query com page_size 1000, required.exclude e
  page_after_value, agrega por formula (o canonical e uma linha por formula:
  vence a entrada com mais propriedades preenchidas) e grava
  parts/nomad/part-<secao>-<bucket>-s00-XXXX.parquet. Cada janela vira um
  commit no Hub; --skip-existing retoma.

Uso (dentro do Job):
    python job_nomad.py --window 20000 --bucket tetragonal --sections electronic
    python job_nomad.py --window 20000 --bucket all --sections all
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

# particao: crystal_system (AND entre secoes funciona para symmetry)
CS = "results.material.symmetry.crystal_system"
BUCKETS = ["tetragonal", "orthorhombic", "monoclinic", "cubic",
           "trigonal", "hexagonal", "triclinic", "none"]

EXCLUDE = [
    "quantities", "files", "writers", "viewers", "authors", "references",
    "datasets", "text_search_contents", "n_quantities", "nomad_version",
    "nomad_commit", "processing_errors", "parser_name", "calc_id",
    "upload_name", "upload_create_time", "publish_time",
    "last_processing_time", "entry_create_time", "entry_name", "mainfile",
    "main_author", "with_embargo", "domain", "comment", "entry_type",
    "sections", "processed", "viewer_groups", "writer_groups", "upload_id",
]


def post(path, payload, token, timeout=600, retries=8):
    """POST com retry: o nginx do NOMAD devolve 502/503/504 esporadico.

    Sem retry um 502 transitorio mata o bucket no meio: o laco faz break e o
    Job termina como COMPLETED com o bucket incompleto (medido em 2026-12-26:
    structure-cubic parou em 2,26 M de 3,36 M na pagina 2260).
    """
    last = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            BASE + path, data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + token,
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code < 500 and e.code != 429:
                raise
            wait = min(300, 5 * 2 ** (attempt - 1))
            log.warning("HTTP %s em %s (tentativa %d/%d), esperando %ds",
                        e.code, path, attempt, retries, wait)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            wait = min(300, 5 * 2 ** (attempt - 1))
            log.warning("rede em %s (tentativa %d/%d): %s, esperando %ds",
                        path, attempt, retries, str(e)[:120], wait)
            time.sleep(wait)
    raise last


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


def build_query(section, bucket):
    """Query da secao + particao por crystal_system."""
    spec = PASSES[section]
    q = {"or": [{q_: {"gt": 0 if typ == "int" else -1e30}}
                for name, (q_, typ) in spec.items()]}
    if bucket == "none":
        q = {"and": [q, {"not": {CS: {"any": BUCKETS[:-1]}}}]}
    elif bucket:
        q = {"and": [q, {CS: bucket}]}
    return q


def fetch_page(token, query, page_after=None, page_size=1000):
    payload = {"query": query,
               "pagination": {"page_size": page_size},
               "required": {"exclude": EXCLUDE}}
    if page_after:
        payload["pagination"]["page_after_value"] = page_after
    return post("/entries/query", payload, token)


def aggregate_by_formula(rows):
    """Uma linha por formula: vence a entrada com mais propriedades preenchidas."""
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
    ap.add_argument("--bucket", default="all",
                    help="crystal_system ou 'all' (todas as particoes)")
    ap.add_argument("--sections", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--commit-every", type=int, default=8,
                    help="janelas acumuladas por commit (o Hub limita a 256 "
                         "commits/hora por repo; 12 Jobs no mesmo repo)")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    token = os.environ.get("NOMAD_TOKEN")
    if not token:
        log.error("NOMAD_TOKEN nao definido")
        return 2

    sections = (list(PASSES) if args.sections == "all"
                else [s.strip() for s in args.sections.split(",") if s.strip()])
    buckets = (BUCKETS if args.bucket == "all"
               else [b.strip() for b in args.bucket.split(",") if b.strip()])
    for s in sections:
        if s not in PASSES:
            log.error("secao desconhecida: %s", s)
            return 2
    for b in buckets:
        if b not in BUCKETS:
            log.error("bucket desconhecido: %s", b)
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
    failed = []
    log.info("inicio nomad sections=%s buckets=%s window=%d",
             sections, buckets, args.window)

    for sec in sections:
        for bucket in buckets:
            query = build_query(sec, bucket)
            buf, n_rows, win = [], 0, 0
            page_after, page_i, total = None, 0, None
            cursor_path = "parts/" + SOURCE + "/cursor-%s-%s.json" % (sec, bucket)

            # retomada: o cursor (page_after_value) e gravado a cada janela.
            # Sem isso, um Job que bate o timeout recomeca do inicio e o
            # --skip-existing so pula os arquivos, nao o download.
            if args.skip_existing and cursor_path in have:
                try:
                    from huggingface_hub import hf_hub_download
                    cp = hf_hub_download(args.repo, cursor_path,
                                         repo_type="dataset")
                    st = json.load(open(cp))
                    page_after = st.get("page_after")
                    win = int(st.get("win", 0))
                    # cursor sem page_after e com janelas gravadas = bucket
                    # completo. Sem esta guarda o laco recomecaria do inicio
                    # e regravaria as mesmas janelas (dados duplicados).
                    if page_after is None and win > 0:
                        log.info("sec=%s bucket=%s ja completo (win=%d), pulando",
                                 sec, bucket, win)
                        continue
                    log.info("retomando sec=%s bucket=%s win=%d cursor=%s",
                             sec, bucket, win, str(page_after)[:16])
                except Exception as e:
                    log.warning("cursor ilegivel: %s", str(e)[:120])

            pending = []   # (path_in_repo, local_path, n_linhas)

            def commit_pending():
                """Um commit por lote de janelas (parquets + cursor juntos).

                O Hub limita a 256 commits/hora por repositorio e sao 12 Jobs
                no mesmo repo: 2 commits por janela (parquet + cursor) estoura
                em minutos (429). Aqui as janelas acumulam em --commit-every e
                vao num create_commit so, com o cursor no mesmo commit
                (atomico: se o commit falha, nada fica pela metade).
                """
                nonlocal pending
                if not pending:
                    return
                from huggingface_hub import CommitOperationAdd
                ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=lp)
                       for rp, lp, _ in pending]
                cp = "/tmp/cursor-%s-%s.json" % (sec, bucket)
                json.dump({"page_after": page_after, "win": win}, open(cp, "w"))
                ops.append(CommitOperationAdd(path_in_repo=cursor_path,
                                              path_or_fileobj=cp))
                for attempt in range(1, 6):
                    try:
                        api.create_commit(
                            repo_id=args.repo, repo_type="dataset",
                            operations=ops,
                            commit_message="ingest nomad %s %s (%d janelas)"
                                           % (sec, bucket, len(pending)))
                        break
                    except Exception as e:
                        msg = str(e)[:200]
                        log.warning("commit falhou tentativa=%d err=%s",
                                    attempt, msg)
                        if "429" in msg or "rate limit" in msg.lower():
                            time.sleep(300 * attempt)
                        else:
                            time.sleep(10 * attempt)
                        if attempt == 5:
                            raise
                log.info("commit %s %s: %d janelas, %d linhas",
                         sec, bucket, len(pending),
                         sum(n for _, _, n in pending))
                pending = []

            def flush(force=False):
                nonlocal buf, win
                if not buf:
                    return
                agg = aggregate_by_formula(buf)
                name = "part-%s-%s-s00-%04d.parquet" % (sec, bucket, win)
                path_in_repo = "parts/" + SOURCE + "/" + name
                if args.skip_existing and path_in_repo in have:
                    log.info("janela %s ja existe, pulando", name)
                else:
                    df = pd.DataFrame(agg)
                    p = "/tmp/" + name
                    df.to_parquet(p, index=False, compression="zstd")
                    pending.append((path_in_repo, p, len(df)))
                    log.info("janela %s linhas=%d (de %d entradas) acumulada",
                             name, len(df), len(buf))
                buf = []
                win += 1
                if force or len(pending) >= args.commit_every:
                    commit_pending()

            incomplete = False
            while True:
                try:
                    d = fetch_page(token, query, page_after, args.page_size)
                except Exception as e:
                    # depois dos retries do post(): o bucket fica INCOMPLETO.
                    # O cursor ja gravado aponta para a proxima pagina, entao
                    # o relancamento com --skip-existing retoma daqui.
                    log.error("FALHA sec=%s bucket=%s pagina=%d: %s",
                              sec, bucket, page_i, str(e)[:200])
                    incomplete = True
                    break
                if total is None:
                    total = d["pagination"]["total"]
                    log.info("sec=%s bucket=%s total=%d", sec, bucket, total)
                data = d.get("data") or []
                if not data:
                    break
                # o cursor gravado no flush tem de ser o da PROXIMA pagina
                page_after = d["pagination"].get("next_page_after_value")
                for e in data:
                    buf.append(parse_entry(e))
                    n_rows += 1
                    if len(buf) >= args.window:
                        flush()
                        if args.limit and n_rows >= args.limit:
                            break
                page_i += 1
                if page_i % 10 == 0:
                    log.info("sec=%s bucket=%s pagina=%d linhas=%d janelas=%d %.0fs",
                             sec, bucket, page_i, n_rows, win,
                             time.monotonic() - t0)
                if args.limit and n_rows >= args.limit:
                    break
                if not page_after:
                    break
            flush(force=True)
            if incomplete:
                log.error("sec=%s bucket=%s INCOMPLETO linhas=%d janelas=%d "
                          "(retomar com --skip-existing)", sec, bucket,
                          n_rows, win)
                failed.append("%s-%s" % (sec, bucket))
            else:
                log.info("sec=%s bucket=%s concluida linhas=%d janelas=%d",
                         sec, bucket, n_rows, win)

    if failed:
        log.error("concluido com %d bucket(s) INCOMPLETO(s): %s (%.0fs)",
                  len(failed), failed, time.monotonic() - t0)
        return 1
    log.info("concluido em %.0fs", time.monotonic() - t0)


if __name__ == "__main__":
    sys.exit(main())
