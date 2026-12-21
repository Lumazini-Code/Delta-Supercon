"""Recupera o membro corrompido do MP dump (idx 88) sem carregar 2,2 GB em RAM.

O membro mp-23129__mp-531527.json.gz tem o CRC do gzip quebrado na origem:
o deflate percorre 2.203.792.602 de 2.208.486.804 bytes e falha no check final.
Os bytes do zip estao integros (CRC do zipfile bate), entao o conteudo e
recuperavel ate o ponto de falha.

Etapas:
  1. baixa o membro via HttpFile (range) e grava o .gz em disco
  2. descomprime em streaming para disco, tolerando o erro final
  3. parseia com ijson em 3 passadas (task_id, formula_pretty, calcs_reversed)
     para manter memoria constante
"""
import io, json, logging, sys, time, zlib, zipfile
from pathlib import Path

sys.path.insert(0, "scripts")
import job_mp_dump as m

OUT = Path("/var/tmp/shard88")
OUT.mkdir(parents=True, exist_ok=True)
GZ = OUT / "member.gz"
JSON = OUT / "member.json"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
log = logging.getLogger("recover88")


def step_download():
    if GZ.exists() and GZ.stat().st_size > 0:
        log.info("gz ja existe bytes=%d, pulando download", GZ.stat().st_size)
        return
    t0 = time.monotonic()
    f = io.BufferedReader(m.HttpFile(m.URL), buffer_size=1 << 20)
    z = zipfile.ZipFile(f)
    entries = [i for i in z.infolist()
               if i.filename.endswith(".json.gz") and not i.filename.startswith("__MACOSX")]
    entries.sort(key=lambda x: x.filename)
    e = entries[88]
    log.info("membro=%s comp=%d descomp=%d", e.filename, e.compress_size, e.file_size)
    raw = z.read(e)
    log.info("lido bytes=%d em %.0fs", len(raw), time.monotonic() - t0)
    GZ.write_bytes(raw)
    log.info("gravado %s bytes=%d", GZ, GZ.stat().st_size)


def step_decompress():
    if JSON.exists() and JSON.stat().st_size > 0:
        log.info("json ja existe bytes=%d, pulando", JSON.stat().st_size)
        return
    raw = GZ.read_bytes()
    log.info("descomprimindo bytes=%d", len(raw))
    d = zlib.decompressobj(31)
    t0 = time.monotonic()
    written = 0
    err = None
    with open(JSON, "wb") as out:
        try:
            for i in range(0, len(raw), 1 << 22):
                chunk = d.decompress(raw[i:i + (1 << 22)])
                out.write(chunk)
                written += len(chunk)
                if written and written % (256 << 20) < (1 << 22):
                    log.info("descomprimido %.2f GB em %.0fs", written / 2**30,
                             time.monotonic() - t0)
            tail = d.flush()
            out.write(tail)
            written += len(tail)
        except Exception as ex:
            err = ex
            log.warning("deflate parou em %.2f GB: %s %s", written / 2**30,
                        type(ex).__name__, str(ex)[:120])
    log.info("descomprimido total=%.2f GB erro=%s em %.0fs", written / 2**30,
             err is not None, time.monotonic() - t0)


if __name__ == "__main__":
    step_download()
    step_decompress()
    log.info("pronto: %s bytes=%d", JSON, JSON.stat().st_size)