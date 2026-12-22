#!/usr/bin/env python3
"""Corrige 3DSC_MP (linha de comentario antes do header) e JARVIS (schema misto)."""
from __future__ import annotations

import io
import json
import logging
import sys
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"
N_ROWS = 50
UA = {"User-Agent": "delta-supercon/0.1 (dataset survey)"}
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("fix2")


def fetch(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save(name: str, df: pd.DataFrame, source: str, note: str = "") -> None:
    df = df.head(N_ROWS)
    df.to_csv(OUT / f"{name}.csv", index=False)
    info = {"name": name, "source": source, "rows_sampled": int(len(df)),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()}, "note": note}
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    log.info("%s: %d linhas, %d colunas", name, len(df), len(df.columns))


# 3DSC_MP: pular a linha de comentario
try:
    url = "https://ndownloader.figshare.com/files/43042882"
    raw = fetch(url)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        m = next(x for x in tf.getmembers()
                 if x.isfile() and x.name.endswith("3DSC_MP.csv"))
        f = tf.extractfile(m)
        txt = f.read().decode("utf-8", "replace")
    lines = txt.splitlines()
    (OUT / "3dsc_mp.head.txt").write_text("\n".join(lines[:N_ROWS + 2]))
    body = [l for l in lines if not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(body[:5000])), nrows=N_ROWS,
                     on_bad_lines="skip")
    save("3dsc_mp", df, url, note=f"3DSC_MP membro {m.name}")
except Exception as e:  # noqa: BLE001
    log.error("3DSC_MP: %s", e)

# JARVIS: ler so o ds.parquet (schema unico) e o primeiro co/*.parquet
try:
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    for name, glob in {
        "jarvis_mp_84k_index": "hf://datasets/colabfit/JARVIS_Materials_Project_84K/ds.parquet",
        "jarvis_mp_84k_co": "hf://datasets/colabfit/JARVIS_Materials_Project_84K/co/co_0.parquet",
    }.items():
        try:
            df = con.execute(f"SELECT * FROM read_parquet('{glob}') LIMIT {N_ROWS}").df()
            save(name, df, glob)
        except Exception as e:  # noqa: BLE001
            log.error("%s: %s", name, e)
except Exception as e:  # noqa: BLE001
    log.error("JARVIS: %s", e)
