"""Recupera um membro corrompido do MP dump (figshare 43350447) por indice.

O membro idx 88 (mp-23129__mp-531527.json.gz) e o idx 115
(mp-531529__mp-568116.json.gz) tem o CRC do gzip quebrado na origem: o deflate
percorre quase todo o arquivo e falha no check final. Os bytes do zip estao
integros (o CRC do zipfile bate), entao o conteudo e recuperavel ate o ponto
de falha.

Etapas (cada uma retomavel, o arquivo em disco e reaproveitado):
  1. baixa o membro via HttpFile (range) e grava o .gz em disco
  2. descomprime em streaming para disco, tolerando o erro final
  3. parseia com ijson em 3 passadas (task_id, formula_pretty, calcs_reversed)
     para manter memoria constante
  4. publica as partes como parts/mp_dump/mp_dump-part-<idx>-r<NN>.parquet

Uso:
    python recover_shard.py --idx 115
    python recover_shard.py --idx 115 --step download
"""
import argparse
import io
import logging
import sys
import time
import zlib
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import job_mp_dump as m

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("recover")


def workdir(idx):
    d = Path("/var/tmp/shard%d" % idx)
    d.mkdir(parents=True, exist_ok=True)
    return d


def step_download(idx):
    out = workdir(idx)
    gz = out / "member.gz"
    if gz.exists() and gz.stat().st_size > 0:
        log.info("gz ja existe bytes=%d, pulando download", gz.stat().st_size)
        return gz
    t0 = time.monotonic()
    f = io.BufferedReader(m.HttpFile(m.URL), buffer_size=1 << 20)
    z = zipfile.ZipFile(f)
    entries = [i for i in z.infolist()
               if i.filename.endswith(".json.gz")
               and not i.filename.startswith("__MACOSX")]
    entries.sort(key=lambda x: x.filename)
    e = entries[idx]
    log.info("membro=%s comp=%d descomp=%d", e.filename, e.compress_size,
             e.file_size)
    raw = z.read(e)
    log.info("lido bytes=%d em %.0fs", len(raw), time.monotonic() - t0)
    gz.write_bytes(raw)
    log.info("gravado %s bytes=%d", gz, gz.stat().st_size)
    return gz


def step_decompress(idx):
    out = workdir(idx)
    gz = out / "member.gz"
    js = out / "member.json"
    if js.exists() and js.stat().st_size > 0:
        log.info("json ja existe bytes=%d, pulando", js.stat().st_size)
        return js
    raw = gz.read_bytes()
    log.info("descomprimindo bytes=%d", len(raw))
    d = zlib.decompressobj(31)
    t0 = time.monotonic()
    written = 0
    err = None
    with open(js, "wb") as fh:
        try:
            for i in range(0, len(raw), 1 << 22):
                chunk = d.decompress(raw[i:i + (1 << 22)])
                fh.write(chunk)
                written += len(chunk)
                if written and written % (256 << 20) < (1 << 22):
                    log.info("descomprimido %.2f GB em %.0fs", written / 2**30,
                             time.monotonic() - t0)
            tail = d.flush()
            fh.write(tail)
            written += len(tail)
        except Exception as ex:
            err = ex
            log.warning("deflate parou em %.2f GB: %s %s", written / 2**30,
                        type(ex).__name__, str(ex)[:120])
    log.info("descomprimido total=%.2f GB erro=%s em %.0fs", written / 2**30,
             err is not None, time.monotonic() - t0)
    return js


def step_extract(idx):
    """Parseia o JSON truncado com ijson e grava as partes em parquet."""
    import ijson
    import numpy as np
    import pandas as pd

    out = workdir(idx)
    js = out / "member.json"
    CHUNK = 2000

    def read_small_column(name):
        res = {}
        t0 = time.monotonic()
        try:
            with open(js, "rb") as f:
                for key, value in ijson.kvitems(f, name):
                    res[key] = value
        except Exception as ex:
            log.warning("%s truncou em %d: %s", name, len(res),
                        type(ex).__name__)
        log.info("%s: %d entradas em %.0fs", name, len(res),
                 time.monotonic() - t0)
        return res

    ids = read_small_column("task_id")
    formulas = read_small_column("formula_pretty")
    reds = {}
    for k, f in formulas.items():
        r = m.reduce_formula(f)
        if r:
            reds[k] = r
    log.info("formulas reduziveis: %d de %d", len(reds), len(formulas))
    # O shard 115 nao tem formula_pretty: a formula sai da propria estrutura,
    # no row_from_calc. Sem isso o extrator descarta 100% das entradas.

    def row_from_calc(cr, red, tid):
        """Converte uma entrada de calcs_reversed em linha canonica.

        Dois formatos aparecem no dump:
          - o do shard 88: output com structure/bandgap/energy_per_atom direto
          - o do shard 115: output so com ionic_steps (trajetoria de relaxacao);
            a estrutura e a energia estao no ULTIMO passo ionico, e nao ha
            bandgap nem energy_per_atom.
        """
        if not cr:
            return None
        o = (cr[0] or {}).get("output") or {}
        st_dict = o.get("structure")
        if st_dict is None:
            steps = o.get("ionic_steps") or []
            if steps:
                last = steps[-1] or {}
                st_dict = last.get("structure")
                if o.get("energy_per_atom") is None and last.get("e_fr_energy") is not None:
                    o = dict(o)
                    o["energy_per_atom"] = last["e_fr_energy"]
        if st_dict is None:
            return None
        cif = ""
        sg = ""
        try:
            from pymatgen.core import Structure
            st = Structure.from_dict(st_dict)
            cif = st.to(fmt="cif")
            sg = str(st.get_space_group_info()[1])
            if not red:
                # Sem formula_pretty (shard 115): a formula sai da estrutura.
                red = m.reduce_formula(st.composition.reduced_formula)
        except Exception:
            cif = ""
        if not red:
            return None
        eps = o.get("epsilon_static") or []
        return {
            "formula_reduced": red,
            "spacegroup": sg,
            "structure_cif": cif,
            "band_gap": o.get("bandgap"),
            "formation_energy": o.get("energy_per_atom"),
            "eps_static": eps[0] if isinstance(eps, list) and eps else np.nan,
            "magmom": (o.get("outcar") or {}).get("total_magnetization"),
            "efermi": o.get("efermi"),
            "source_id": tid,
        }

    rows = []
    written = 0
    skipped = 0
    parts = []
    t0 = time.monotonic()
    try:
        with open(js, "rb") as f:
            for key, cr in ijson.kvitems(f, "calcs_reversed"):
                # red pode ser None (shard sem formula_pretty): o row_from_calc
                # deriva a formula da estrutura nesse caso.
                red = reds.get(key)
                row = row_from_calc(cr, red, ids.get(key))
                if row is None:
                    skipped += 1
                    continue
                rows.append(row)
                if len(rows) >= CHUNK:
                    df = pd.DataFrame(rows)
                    for c in m.NUMERIC_PROPS | {"efermi"}:
                        if c in df.columns:
                            df[c] = pd.to_numeric(df[c], errors="coerce")
                    df = m.finalize(df, "mp_dump", "v2022.10.28",
                                    "figshare-43350447")
                    p = out / ("recovered-part-" + format(len(parts), "04d")
                               + ".parquet")
                    df.to_parquet(p, index=False, compression="zstd")
                    parts.append(p)
                    written += len(df)
                    log.info("parte %s linhas=%d total=%d em %.0fs", p.name,
                             len(df), written, time.monotonic() - t0)
                    rows = []
    except Exception as ex:
        log.warning("calcs_reversed truncou: %s %s", type(ex).__name__,
                    str(ex)[:100])

    if rows:
        df = pd.DataFrame(rows)
        for c in m.NUMERIC_PROPS | {"efermi"}:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = m.finalize(df, "mp_dump", "v2022.10.28", "figshare-43350447")
        p = out / ("recovered-part-" + format(len(parts), "04d") + ".parquet")
        df.to_parquet(p, index=False, compression="zstd")
        parts.append(p)
        written += len(df)

    log.info("extraido linhas=%d partes=%d puladas=%d em %.0fs",
             written, len(parts), skipped, time.monotonic() - t0)
    return parts


def step_upload(idx, parts, repo):
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = []
    for i, p in enumerate(parts):
        name = "mp_dump-part-" + format(idx, "04d") + "-r" + format(i, "02d") \
            + ".parquet"
        ops.append(CommitOperationAdd(
            path_in_repo="parts/mp_dump/" + name, path_or_fileobj=str(p)))
    if not ops:
        log.warning("nada para enviar")
        return
    HfApi().create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message="recupera shard %d do mp_dump: %d partes"
                                         % (idx, len(ops)))
    log.info("enviadas %d partes do shard %d", len(ops), idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, required=True,
                    help="indice do membro no zip (ex: 115)")
    ap.add_argument("--repo", default="Lumazini-Code/delta-supercon")
    ap.add_argument("--step", default="all",
                    choices=["all", "download", "decompress", "extract",
                             "upload"])
    args = ap.parse_args()

    if args.step in ("all", "download"):
        step_download(args.idx)
    if args.step in ("all", "decompress"):
        step_decompress(args.idx)
    parts = []
    if args.step in ("all", "extract"):
        parts = step_extract(args.idx)
    if args.step in ("all", "upload"):
        if not parts:
            parts = sorted(workdir(args.idx).glob("recovered-part-*.parquet"))
        step_upload(args.idx, parts, args.repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
