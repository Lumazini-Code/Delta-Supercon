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
"""Ingere o COD (Crystallography Open Database) no dataset canonico.

Fonte: https://www.crystallography.net/cod/ — 535.110 entradas, **CC0 / dominio
publico** (ao contrario do ICSD, que e comercial). Sao CIFs **experimentais**
(difracao de raio-X), nao DFT.

O que o COD agrega: estrutura experimental em escala. As fontes atuais do
canonical sao quase todas DFT relaxada; o COD traz a estrutura medida, com
grupo espacial real, celula, R-factors, DOI e ano.

O que o COD NAO tem: band_gap, e_above_hull, formation_energy, magmom — nada de
DFT. Entra como fonte de estrutura + proveniencia, e o resto fica ausente (o
gate reporta isso).

## Como enumerar as entradas (medido 2026-12-22)

NAO existe bulk download: todas as URLs `cod-cifs.tar.bz2` dao 404. A API
`/cod/result?format=json` trunca acima de ~6 MB (JSON invalido) e ignora
`offset`/`page`/`start` — devolve sempre os mesmos 80 registros. O caminho que
funciona e `result.php?year=YYYY&format=json`, que devolve TODAS as entradas
daquele ano: somando 101 anos (1920-2026) da **527.589 entradas** em 192 s.

A diferenca para as 535.110 do site e o filtro padrao do COD, que exclui
`method = theoretical` e duplicatas (`duplicateof IS NULL`). E o que queremos:
estrutura experimental.

Depois de enumerar, o CIF de cada entrada vem de `/cod/<id>.cif`. Medido:
8,6 CIF/s com 8 threads (1,3 com 1; 6,2 com 16 — degrada acima de 8).

## Mapeamento para o canonico

    formula_reduced   <- _chemical_formula_sum (via pymatgen)
    structure_cif     <- o proprio CIF
    spacegroup        <- _symmetry_Int_Tables_number (ou H-M via pymatgen)
    source            <- "cod"
    source_id         <- o id do COD

Uso (dentro do Job):
    python job_cod.py --limit 5000
    python job_cod.py --shard 0/8 --skip-existing
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import logging
import re
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "Lumazini-Code/delta-supercon"
SOURCE = "cod"
VERSION = "cod-2026-12-22"
UA = {"User-Agent": "delta-supercon/0.1 (cod ingest)"}

BASE = "https://www.crystallography.net/cod/"
YEAR_URL = BASE + "result.php?year=%d&format=json"
CIF_URL = BASE + "%s.cif"

YEARS = list(range(1920, 2027))
WORKERS = 8          # teto por Job; o COD cobra por conexao concorrente
WINDOW = 5000        # 20 mil virava ~30 h com o handshake TLS nao reaproveitado
LEGACY_WINDOW = 20000  # janela das partes antigas (nome pelo indice)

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
    "spacegroup", "structure_cif", "has_cif", "family", "is_organic", "label_state", "Tc_K",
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
log = logging.getLogger("cod")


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
    """Organico = tem C e H na formula.

    A regra antiga classificava qualquer formula com O como "oxide", o que
    pegava 2.750 organicos nesta fonte (68% dos organicos do COD) e os
    misturava com oxidos inorganicos no split estratificado.
    """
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
    # Organico vem ANTES de carbon e oxide: a regra antiga de carbon pegava
    # 1.545 organicos (C sem O, <=3 elementos) e a de oxide pegava 2.112.
    if "C" in elems and "H" in elems:
        return "organic"
    if "C" in elems and not ({"O"} & elems) and len(elems) <= 3:
        return "carbon"
    if "O" in elems:
        return "oxide"
    return "other"


# Uma conexao TLS por thread, reaproveitada entre CIFs. O handshake do COD
# custa ~5,5 s (TCP 0,23 s; TLS e o gargalo), e abrir conexao nova a cada CIF
# — o que urllib.request.urlopen faz — limita a taxa a ~0,18 CIF/s com 2
# threads. Medido com keep-alive, no mesmo servidor: 2,83 CIF/s (2 threads).
_TLS = threading.local()


def _conn(host, port):
    """Conexao HTTPSKeep-alive da thread atual (cria na primeira chamada)."""
    c = getattr(_TLS, "conn", None)
    if c is None:
        c = http.client.HTTPSConnection(host, port, timeout=60,
                                        context=ssl.create_default_context())
        _TLS.conn = c
    return c


def _drop_conn():
    c = getattr(_TLS, "conn", None)
    if c is not None:
        try:
            c.close()
        except Exception:
            pass
    _TLS.conn = None


def fetch(url, timeout=60, retries=4):
    """GET com retry e backoff, reaproveitando a conexao TLS da thread.

    Conexao morta pelo servidor levanta a cada request: nesse caso a conexao e
    descartada e a proxima tentativa abre outra. Nao usa urllib porque ele
    fecha a conexao a cada chamada.
    """
    u = urllib.parse.urlsplit(url)
    last = None
    for attempt in range(1, retries + 1):
        try:
            c = _conn(u.hostname, u.port or 443)
            path = u.path + (("?" + u.query) if u.query else "")
            c.request("GET", path, headers=UA)
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise IOError("HTTP %d" % r.status)
            return body
        except Exception as e:
            last = e
            _drop_conn()
            if attempt == retries:
                break
            time.sleep(2 ** attempt)
    raise last


def fetch_year_ids(year, max_attempts=25):
    """Enumera os ids de um ano, tolerando a truncagem do servidor.

    O servidor do COD corta a resposta no meio (IncompleteRead / Remote end
    closed) de forma FLAKY: medido no ano 2012 (27.656 entradas), 8 tentativas
    seguidas falharam com parciais de 0,5 a 12 mil ids, e a 8a veio completa.
    Cada parcial traz ids DIFERENTES, entao a uniao dos parciais converge para
    o ano inteiro — medido: 3% -> 30% -> 37% -> 44% -> 100% em 8 tentativas.

    Por isso nao basta retry: e preciso ACUMULAR os ids de cada parcial
    (IncompleteRead traz os bytes recebidos em .partial) e repetir ate a
    resposta vir completa ou a uniao parar de crescer.
    """
    url = YEAR_URL % year
    ids = set()
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r:
                raw = r.read()
            d = json.loads(raw)
            for rec in d:
                fid = rec.get("file")
                if fid:
                    ids.add(str(fid))
            log.info("ano %d completo: %d entradas (tentativa %d)",
                     year, len(ids), attempt)
            return ids
        except http.client.IncompleteRead as e:
            got = set(m.decode() for m in
                      re.findall(rb'"file":"(\d+)"', e.partial))
            before = len(ids)
            ids |= got
            log.info("ano %d parcial t%d: %d ids, uniao=%d (+%d)",
                     year, attempt, len(got), len(ids), len(ids) - before)
        except Exception as e:
            log.warning("ano %d tentativa %d: %s %s", year, attempt,
                        type(e).__name__, str(e)[:80])
        time.sleep(2)
    log.warning("ano %d: %d ids apos %d tentativas (pode estar incompleto)",
                year, len(ids), max_attempts)
    return ids


def enumerate_ids(limit=None, shard=(0, 1), sample=False, seed=42):
    """Enumera os ids do COD somando os anos.

    `result.php?year=YYYY&format=json` devolve todas as entradas do ano; a API
    `/result` normal trunca em ~6 MB e ignora paginacao. Somando 101 anos dao
    527.589 entradas (o site diz 535.110; a diferenca e o filtro padrao que
    exclui theoretical e duplicatas).

    `sample=True` embaralha antes de cortar em `limit`. Sem isso o corte pega
    os primeiros ids da lista ordenada, que sao os mais antigos do COD (anos
    1920-1980) — e a literatura antiga tem mais CIF com ocupacao parcial e
    simetria mal descrita, o que enviesa a medicao de novidade.
    """
    shard_i, shard_n = shard
    ids = []
    t0 = time.monotonic()
    for y in YEARS:
        got = fetch_year_ids(y)
        ids.extend(got)
        # Pausa curta entre anos: 5 Jobs x 8 threads = 40 conexoes simultaneas
        # ao mesmo servidor, e a rajada e o que dispara o rate limit.
        time.sleep(0.3)
        if len(ids) % 50000 < 30000:
            log.info("enumerado ano=%d total=%d %.0fs", y, len(ids),
                     time.monotonic() - t0)
    ids = sorted(set(ids))
    log.info("ids unicos=%d em %.0fs", len(ids), time.monotonic() - t0)
    ids = ids[shard_i::shard_n]
    if sample:
        import random
        rnd = random.Random(seed)
        rnd.shuffle(ids)
        log.info("amostra aleatoria seed=%d", seed)
    if limit:
        ids = ids[:limit]
    log.info("shard %d/%d -> %d ids", shard_i, shard_n, len(ids))
    return ids


IDS_PATH = "cod_ids.txt"


def save_ids(repo, ids):
    """Grava a lista de ids no Hub (um id por linha).

    A enumeracao e o passo fragil: o servidor do COD corta a resposta no meio
    (IncompleteRead) e, com 5 Jobs enumerando em paralelo, a contencao derruba
    a taxa — medido: 1 Job sozinho enumerou 514.527 ids com 5 warnings; 5 Jobs
    em paralelo enumeraram 256.414 (metade). Por isso a enumeracao roda UMA vez
    e o resultado fica no Hub; os shards leem a lista em vez de re-enumerar.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    p = Path("/tmp") / IDS_PATH
    p.write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")
    HfApi().create_commit(
        repo_id=repo, repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=IDS_PATH,
                                       path_or_fileobj=str(p))],
        commit_message="cod: lista de %d ids enumerados" % len(ids))
    log.info("ids salvos no Hub: %d", len(ids))


def load_ids(repo):
    """Le a lista de ids do Hub. Devolve None se nao existir."""
    from huggingface_hub import hf_hub_download

    try:
        p = hf_hub_download(repo, IDS_PATH, repo_type="dataset")
    except Exception as e:
        log.warning("lista de ids nao encontrada no Hub: %s", str(e)[:100])
        return None
    ids = [x.strip() for x in Path(p).read_text().splitlines() if x.strip()]
    log.info("ids lidos do Hub: %d", len(ids))
    return ids


def fetch_cif(cid):
    """Baixa o CIF de um id. Devolve (id, texto) ou (id, None).

    Usa o fetch com retry: sob rajada o servidor derruba a conexao, e sem
    retry o CIF vira falha definitiva (medido: 79 de 5000 na amostra).
    """
    try:
        raw = fetch(CIF_URL % cid, timeout=30, retries=3)
        return cid, raw.decode("utf-8", "replace")
    except Exception:
        return cid, None


def parse_cif(cid, text):
    """Extrai formula e grupo espacial do CIF.

    O CIF do COD traz `_chemical_formula_sum` com espacos
    ('C5 H17 Al N2 O8 P2') e `_symmetry_Int_Tables_number` quando ha simetria.
    Nem todo CIF traz o numero: medido em 5 entradas, 2 so tinham o simbolo
    H-M. Nesse caso o pymatgen resolve (`get_space_group_info` devolve o
    numero), ao custo de parsear a estrutura.
    """
    if not text:
        return None
    formula = None
    sg = ""
    for line in text.splitlines():
        s = line.strip()
        # A linha pode vir so com a chave, sem valor (CIF malformado): split
        # devolve 1 elemento e [1] levanta IndexError, que derrubou o Job.
        parts = s.split(None, 1)
        if len(parts) < 2:
            continue
        if parts[0] == "_chemical_formula_sum":
            formula = parts[1].strip().strip("'\"")
        elif parts[0] == "_symmetry_Int_Tables_number":
            sg = parts[1].strip().strip("'\"")
    red = reduce_formula(formula)
    if not red:
        return None
    if not sg:
        try:
            from pymatgen.core import Structure
            st = Structure.from_str(text, fmt="cif")
            sg = str(st.get_space_group_info()[1])
        except Exception:
            sg = ""
    return {
        "formula_reduced": red,
        "spacegroup": sg,
        "structure_cif": text,
        "source_id": cid,
    }


def build_rows(ids, workers=WORKERS):
    rows = []
    fail = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (cid, text) in enumerate(ex.map(fetch_cif, ids)):
            if text is None:
                fail += 1
                continue
            # Um CIF malformado nao pode derrubar o Job inteiro: o parse fica
            # isolado por entrada e a falha e contada, nao propagada.
            try:
                r = parse_cif(cid, text)
            except Exception as e:
                log.warning("parse falhou id=%s err=%s", cid, str(e)[:100])
                fail += 1
                continue
            if r is None:
                fail += 1
                continue
            rows.append(r)
            if (i + 1) % 2000 == 0:
                log.info("cif %d/%d ok=%d fail=%d %.0fs", i + 1, len(ids),
                         len(rows), fail, time.monotonic() - t0)
    log.info("cif concluido ok=%d fail=%d em %.0fs", len(rows), fail,
             time.monotonic() - t0)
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
                    help="max entradas (teste)")
    ap.add_argument("--window", type=int, default=WINDOW,
                    help="linhas por janela; cada janela vira um commit")
    ap.add_argument("--shard", default="0/1",
                    help="fatia i/n dos ids, ex: 0/8")
    ap.add_argument("--skip-existing", action="store_true",
                    help="pula janelas que ja existem no Hub (retomada)")
    ap.add_argument("--workers", type=int, default=WORKERS,
                    help="threads de download de CIF (8 e o teto medido)")
    ap.add_argument("--sample", action="store_true",
                    help="embaralha os ids antes do --limit (amostra aleatoria)")
    ap.add_argument("--enumerate-only", action="store_true",
                    help="so enumera os ids e grava a lista no Hub (rodar 1 vez)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if not (0 <= shard_i < shard_n):
        log.error("shard invalido %s", args.shard)
        return 2
    log.info("inicio cod limit=%s window=%d shard=%d/%d workers=%d",
             args.limit, args.window, shard_i, shard_n, args.workers)

    sha = hashlib.sha256((VERSION + "|" + BASE).encode()).hexdigest()
    up = BatchUploader(args.repo, "parts/" + SOURCE, batch_size=1)

    # A enumeracao e o passo fragil (o servidor corta a resposta e a contencao
    # entre Jobs derruba a taxa). Por isso ela roda UMA vez, com
    # --enumerate-only, e a lista fica no Hub; os shards leem dela.
    ids = None
    if not args.enumerate_only:
        ids = load_ids(args.repo)
    if ids is None:
        ids = enumerate_ids(limit=None, shard=(0, 1), sample=args.sample,
                            seed=args.seed)
        if args.enumerate_only:
            save_ids(args.repo, ids)
            log.info("enumeracao concluida: %d ids (--enumerate-only)", len(ids))
            return 0
        # Sem a lista no Hub, cada shard enumera e fatia localmente.
        ids = ids[shard_i::shard_n]
    else:
        ids = ids[shard_i::shard_n]
    if args.limit:
        ids = ids[:args.limit]
    log.info("shard %d/%d -> %d ids", shard_i, shard_n, len(ids))
    if not ids:
        log.error("nenhum id enumerado")
        return 1

    win = 0
    total = 0
    for i in range(0, len(ids), args.window):
        chunk = ids[i:i + args.window]
        # O nome leva o shard: com 5 Jobs em paralelo, todos comecariam em
        # i=0 e escreveriam no mesmo parquet, sobrescrevendo um ao outro.
        # O sufixo e o OFFSET no shard, nao o indice da janela: as partes de
        # 20 mil usavam o indice, entao com janela de 5 mil o indice 1
        # passaria a apontar para outra faixa de ids e o --skip-existing
        # pularia ids que nunca foram baixados.
        name = ("part-s" + format(shard_i, "02d") + "-"
                + format(i, "06d") + ".parquet")
        path_in_repo = "parts/" + SOURCE + "/" + name
        # Partes antigas (janela de 20 mil, nome pelo indice): a faixa que elas
        # cobrem ja foi baixada, entao a janela nova e pulada.
        legacy = ("part-s" + format(shard_i, "02d") + "-"
                  + format(i // LEGACY_WINDOW, "04d") + ".parquet")
        if args.skip_existing:
            found = _part_exists(args.repo, path_in_repo)
            if not found:
                found = _part_exists(args.repo, "parts/" + SOURCE + "/" + legacy)
            if found:
                log.info("janela ja existe, pulando %s (offset %d)", name, i)
                win += 1
                continue
        df = build_rows(chunk, workers=args.workers)
        if df.empty:
            log.warning("janela vazia %s", name)
            win += 1
            continue
        df = finalize(df, sha)
        up.add(df, name)
        total += len(df)
        win += 1
        log.info("janela %d concluida linhas=%d total=%d %.0fs",
                 win, len(df), total, time.monotonic() - t0)

    up.flush()
    log.info("fim cod janelas=%d linhas=%d partes_enviadas=%d em %.0fs",
             win, total, up.sent, time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
