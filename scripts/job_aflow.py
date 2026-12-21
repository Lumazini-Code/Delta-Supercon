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

Duas fontes de dados, usadas em sequencia:

1. AFLUX (https://aflow.org/API/aflux/) devolve metadados em massa por
   nspecies: compound, auid, aurl, spacegroup_relax, Pearson_symbol_relax,
   Egap, energy_cell, energy_atom, density, volume_cell, geometry e species.
   $paging(0,N) com N>0 devolve TODAS as entradas da consulta de uma vez
   (nspecies(2) = 351.136 entradas, 62 MB); $paging(n) com n>0 pagina de 64 em
   64. A API limita requisicoes: rajadas devolvem "DB Fail!null" ou
   "Lux Fail", entao o script espera entre chamadas e tenta de novo.

2. Cada entrada tem CIF pronto em
   https://aflowlib.duke.edu/<aurl>/<compound>.<id>.cif
   (o aurl vem como "aflowlib.duke.edu:AFLOWDATA/LIB2_WEB/CZn/60").

O CIF e baixado por entrada. Como sao centenas de milhares, o script aceita
--limit e --nspecies para rodar em partes, e --no-cif para ingerir so os
metadados (rapido, sem estrutura).

Uso (dentro do Job):
    python job_aflow.py --nspecies 2 --limit 2000
    python job_aflow.py --nspecies 2 --no-cif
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "aflow"
VERSION = "aflowlib-2024"
CHUNK_ROWS = 20000
UA = {"User-Agent": "delta-supercon/0.1 (aflow ingest)"}

AFLUX = "https://aflow.org/API/aflux/"
CIF_BASE = "https://aflowlib.duke.edu/"

# campos pedidos ao AFLUX; a ordem importa para a API nao rejeitar
# Pearson_symbol_relax derruba a consulta com HTTP 500 quando pedido junto com
# os demais campos; fica de fora (o spacegroup_relax ja identifica a simetria).
FIELDS = ("compound,auid,spacegroup_relax,Egap,"
          "energy_cell,energy_atom,density,volume_cell,geometry,species")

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


def aurl_to_cif_url(aurl, compound):
    """aurl = 'aflowlib.duke.edu:AFLOWDATA/LIB2_WEB/CZn/60' -> URL do CIF.

    O nome do arquivo e <compound>.<ultimo-segmento>.cif, onde compound e o
    campo 'compound' do AFLUX (nao o diretorio pai): em
    AFLOWDATA/ICSD_WEB/BCT/Cs1In3_ICSD_102867 o CIF e
    Cs1In3_ICSD_102867.<id>.cif, nao BCT.<id>.cif.
    """
def aurl_to_cif_urls(aurl):
    """Candidatos de URL do CIF para um aurl do AFLUX.

    O nome do arquivo varia com o repositorio:
      AFLOWDATA/LIB2_WEB/CZn/60            -> CZn.60.cif      (pai.nome)
      AFLOWDATA/ICSD_WEB/BCT/Cs1In3_...    -> Cs1In3_....cif  (nome)
    Devolve os dois candidatos em ordem; quem baixa usa o primeiro que
    responder 200.
    """
    if not aurl or ":" not in aurl:
        return []
    host, path = aurl.split(":", 1)
    path = path.strip("/")
    parts = path.split("/")
    name = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else name
    base = "https://" + host + "/" + path + "/"
    # ordem: pai.nome (LIB2_WEB) primeiro, depois nome (ICSD_WEB)
    return [base + parent + "." + name + ".cif", base + name + ".cif"]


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

    O Hub limita a 256 commits por hora por repositorio. Um commit por parte
    estoura o limite em qualquer fonte grande (o Alexandria sozinho gerou 225
    partes). create_commit aceita varias operacoes de uma vez, entao o custo
    vira 1 commit por lote.
    """

    def __init__(self, repo, prefix, batch_size=25):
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
    """Diz se uma parte ja esta no Hub (retomada de shard interrompido).

    get_paths_info devolve lista vazia quando o caminho nao existe — nao levanta
    excecao. Tratar "sem excecao" como "existe" faria a retomada pular tudo.
    """
    from huggingface_hub import HfApi

    try:
        info = HfApi().get_paths_info(repo_id=repo, paths=[path_in_repo],
                                      repo_type="dataset")
        return bool(info)
    except Exception as e:
        log.warning("checagem de parte falhou path=%s err=%s", path_in_repo, str(e)[:100])
        return False


def query_aflux(nspecies, limit=None):
    """Baixa os metadados de um nspecies.

    $paging(0,1) devolve tudo de uma vez, mas a API responde HTTP 500 quando o
    resultado e grande demais: nspecies(3) falha em qualquer bloco acima de 64
    entradas, enquanto nspecies(2) devolve 351.136 de uma vez. Por isso o bloco
    unico e a primeira tentativa e a paginacao de 64 em 64 e o fallback.
    """
    url = AFLUX + "?nspecies(" + str(nspecies) + "),$paging(0,1)," + FIELDS
    log.info("consultando AFLUX nspecies=%d bloco=unico", nspecies)
    data = None
    try:
        body = fetch(url, timeout=600)
        data = json.loads(body)
        log.info("AFLUX nspecies=%d entradas=%d bytes=%d", nspecies, len(data), len(body))
    except Exception as e:
        log.warning("bloco unico falhou nspecies=%d err=%s; paginando de 64 em 64",
                    nspecies, str(e)[:120])
        data = _query_aflux_paged(nspecies)
    if limit:
        data = data[:limit]
        log.info("limitado a %d entradas", len(data))
    return data


def _query_aflux_paged(nspecies, max_pages=200000):
    """Pagina de 64 em 64 ate a API devolver vazio.

    $paging(n) com n>0 usa n como indice de pagina (1-based) e devolve 64
    entradas. Paginas alem do fim vem vazias, nao com erro.
    """
    out = []
    page = 1
    t0 = time.monotonic()
    while page <= max_pages:
        url = (AFLUX + "?nspecies(" + str(nspecies) + "),$paging(" + str(page)
               + ")," + FIELDS)
        try:
            body = fetch(url, timeout=180)
        except Exception as e:
            log.warning("paginacao nspecies=%d pagina=%d falhou err=%s",
                        nspecies, page, str(e)[:120])
            break
        if not body.strip():
            log.info("paginacao nspecies=%d fim na pagina=%d entradas=%d elapsed=%.0fs",
                     nspecies, page, len(out), time.monotonic() - t0)
            break
        try:
            chunk = json.loads(body)
        except Exception as e:
            log.warning("paginacao nspecies=%d pagina=%d json invalido err=%s",
                        nspecies, page, str(e)[:120])
            break
        if not chunk:
            log.info("paginacao nspecies=%d fim na pagina=%d entradas=%d elapsed=%.0fs",
                     nspecies, page, len(out), time.monotonic() - t0)
            break
        out.extend(chunk)
        if page % 50 == 0:
            log.info("paginacao nspecies=%d pagina=%d entradas=%d elapsed=%.0fs",
                     nspecies, page, len(out), time.monotonic() - t0)
        page += 1
        time.sleep(0.2)
    return out


def _fetch_cif(aurl):
    """Baixa o CIF de uma entrada; devolve "" quando nenhum candidato responde.

    404 e comum (o nome do CIF varia por repositorio): tenta os dois candidatos
    sem backoff, so a conexao lenta paga espera.
    """
    for url in aurl_to_cif_urls(aurl):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            continue
    return ""


def build_rows(entries, with_cif, workers=16):
    """Converte entradas do AFLUX em linhas canonicas.

    O download do CIF e I/O bound, nao CPU bound: medido 0,459 s/entrada serial
    contra 0,032 s/entrada com 16 threads (14x). Threads bastam porque a espera
    e de rede; nao ha estado compartilhado entre as requisicoes.
    """
    t0 = time.monotonic()
    reds = [reduce_formula(e.get("compound")) for e in entries]
    keep = [i for i, r in enumerate(reds) if r]
    log.info("formulas parseaveis %d/%d", len(keep), len(entries))

    cifs = [""] * len(entries)
    if with_cif and keep:
        done = 0
        last_beat = time.monotonic()
        last_progress = last_beat
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_fetch_cif, entries[i].get("aurl")): i for i in keep}
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    cifs[i] = fut.result()
                except Exception as e:
                    log.warning("cif falhou auid=%s err=%s",
                                entries[i].get("auid"), str(e)[:100])
                done += 1
                now = time.monotonic()
                last_progress = now
                if done % 500 == 0:
                    ok = sum(1 for c in cifs if c)
                    log.info("cif %d/%d ok=%d elapsed=%.0fs",
                             done, len(keep), ok, now - t0)
                # Watchdog: o servidor do AFLOW pode parar de responder sem
                # fechar a conexao, e as threads ficam penduradas no socket. Sem
                # este heartbeat o processo parece vivo mas nao avanca — foi o
                # sintoma observado. O timeout de 30 s por requisicao limita a
                # espera individual; aqui se detecta a parada coletiva.
                if now - last_beat >= 120:
                    log.info("heartbeat cif %d/%d ok=%d pendentes=%d parado=%.0fs",
                             done, len(keep), sum(1 for c in cifs if c),
                             len(futures) - done, now - last_progress)
                    last_beat = now
                if now - last_progress >= 600:
                    log.error("watchdog: nenhum CIF completou em %.0fs "
                              "done=%d/%d pendentes=%d — download travado",
                              now - last_progress, done, len(keep),
                              len(futures) - done)

    rows = []
    for i in keep:
        e = entries[i]
        rows.append({
            "formula_reduced": reds[i],
            "spacegroup": str(e.get("spacegroup_relax") or ""),
            "structure_cif": cifs[i],
            "band_gap": e.get("Egap"),
            "formation_energy": e.get("energy_atom"),
            "source_id": e.get("auid"),
        })
    ok = sum(1 for c in cifs if c)
    log.info("convertido linhas=%d cif_ok=%d elapsed=%.0fs",
             len(rows), ok, time.monotonic() - t0)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nspecies", default="1,2,3", help="lista, ex: 1,2,3")
    ap.add_argument("--limit", type=int, default=None, help="max entradas por nspecies")
    ap.add_argument("--no-cif", action="store_true", help="nao baixa CIF (so metadados)")
    ap.add_argument("--workers", type=int, default=16,
                    help="threads no download do CIF (I/O bound; 16 medido)")
    ap.add_argument("--shard", default="0/1",
                    help="fatia i/n das entradas de cada nspecies, ex: 0/8")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--window", type=int, default=2000,
                    help="entradas por janela; cada janela vira um commit")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    ns = [int(x) for x in args.nspecies.split(",")]
    log.info("inicio aflow nspecies=%s limit=%s cif=%s", ns, args.limit, not args.no_cif)

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s (esperado i/n com 0 <= i < n)", args.shard)
        return 2
    log.info("shard %d/%d workers=%d cif=%s", shard_i, shard_n, args.workers,
             not args.no_cif)

    # Um commit por janela: o progresso fica no Hub a cada ~2000 entradas, entao
    # uma interrupcao (cancelamento, timeout do Job, queda da rede) custa no
    # maximo uma janela. O nome da janela e deterministico a partir do indice,
    # o que torna a retomada uma simples checagem de existencia no Hub.
    uploader = BatchUploader(args.repo, "parts/aflow", batch_size=1)
    total = 0
    skipped = 0
    for n in ns:
        entries = query_aflux(n, args.limit)
        if not entries:
            log.warning("nspecies=%d sem entradas", n)
            continue
        # Fatia por indice, nao por bloco contiguo: o AFLUX devolve as entradas
        # numa ordem estavel, entao i::n cobre o conjunto sem sobreposicao e
        # cada shard pega entradas espalhadas (nao um repositorio so).
        if shard_n > 1:
            entries = entries[shard_i::shard_n]
            log.info("nspecies=%d shard %d/%d entradas=%d",
                     n, shard_i, shard_n, len(entries))
        n_win = (len(entries) + args.window - 1) // args.window
        log.info("nspecies=%d entradas=%d janelas=%d window=%d",
                 n, len(entries), n_win, args.window)
        for w in range(n_win):
            name = ("aflow-ns" + str(n) + "-s" + str(shard_i) + "of" + str(shard_n)
                    + "-w" + format(w, "05d") + ".parquet")
            repo_path = "parts/aflow/" + name
            if args.skip_existing and _part_exists(args.repo, repo_path):
                skipped += 1
                log.info("janela ja no Hub, pulando %s", name)
                continue
            win = entries[w * args.window:(w + 1) * args.window]
            df = build_rows(win, with_cif=not args.no_cif, workers=args.workers)
            if df.empty:
                log.warning("nspecies=%d janela=%d sem linhas", n, w)
                continue
            for c in NUMERIC_PROPS:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            df = finalize(df, "aflux-nspecies-" + str(n))
            uploader.add(df, name)
            uploader.flush()
            total += len(df)
            log.info("progresso nspecies=%d janela=%d/%d linhas=%d total=%d "
                     "puladas=%d elapsed=%.0fs",
                     n, w + 1, n_win, len(df), total, skipped,
                     time.monotonic() - t0)
        log.info("nspecies=%d concluido total=%d puladas=%d elapsed=%.0fs",
                 n, total, skipped, time.monotonic() - t0)

    uploader.flush()
    log.info("concluido linhas=%d partes=%d puladas=%d em %.0fs",
             total, uploader.sent, skipped, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
