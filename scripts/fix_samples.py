#!/usr/bin/env python3
"""Corrige as amostras que falharam ou sairam erradas no fetch_samples.py."""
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
log = logging.getLogger("fix_samples")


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


# 1. SuperCon: TSV
try:
    url = "https://mdr.nims.go.jp/filesets/2347b413-9c15-43b7-90e6-41fe9243b1a5/download"
    raw = fetch(url).decode("utf-8", "replace")
    lines = raw.splitlines()
    (OUT / "supercon_mdr_oandm.head.txt").write_text("\n".join(lines[:N_ROWS + 1]))
    df = pd.read_csv(io.StringIO("\n".join(lines[:5000])), sep="\t", nrows=N_ROWS,
                     on_bad_lines="skip")
    save("supercon_mdr_oandm", df, url, note="SuperCon MDR 2024-03-22, oxide+metal, TSV")
except Exception as e:  # noqa: BLE001
    log.error("SuperCon: %s", e)

# 2. 3DSC_MP: ignorar AppleDouble (._*) e pegar o CSV real
try:
    url = "https://ndownloader.figshare.com/files/43042882"
    raw = fetch(url)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        members = [m for m in tf.getmembers()
                   if m.isfile() and not Path(m.name).name.startswith("._")]
        log.info("3DSC_MP membros reais: %s", [m.name for m in members][:10])
        for m in members:
            if m.name.lower().endswith((".csv", ".txt")):
                f = tf.extractfile(m)
                if f is None:
                    continue
                txt = f.read().decode("utf-8", "replace")
                lines = txt.splitlines()
                (OUT / "3dsc_mp.head.txt").write_text("\n".join(lines[:N_ROWS + 1]))
                df = pd.read_csv(io.StringIO("\n".join(lines[:5000])), nrows=N_ROWS,
                                 on_bad_lines="skip")
                save("3dsc_mp", df, url, note=f"3DSC_MP membro {m.name}")
                break
except Exception as e:  # noqa: BLE001
    log.error("3DSC_MP: %s", e)

# 3. OSC-Superconductor: CSV na raiz do repo
try:
    for fn in ["active_challenge.csv", "candidates.csv"]:
        url = f"https://huggingface.co/datasets/FINAL-Bench/OSC-Superconductor/resolve/main/{fn}"
        raw = fetch(url).decode("utf-8", "replace")
        lines = raw.splitlines()
        (OUT / f"osc_{Path(fn).stem}.head.txt").write_text("\n".join(lines[:N_ROWS + 1]))
        df = pd.read_csv(io.StringIO("\n".join(lines[:5000])), nrows=N_ROWS,
                         on_bad_lines="skip")
        save(f"osc_{Path(fn).stem}", df, url, note=fn)
except Exception as e:  # noqa: BLE001
    log.error("OSC: %s", e)

# 4. JARVIS: union_by_name
try:
    import duckdb
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    glob = "hf://datasets/colabfit/JARVIS_Materials_Project_84K/**/*.parquet"
    df = con.execute(
        f"SELECT * FROM read_parquet('{glob}', union_by_name=true) LIMIT {N_ROWS}"
    ).df()
    total = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{glob}', union_by_name=true)"
    ).fetchone()[0]
    save("jarvis_mp_84k", df, glob, note=f"total_rows={total}")
except Exception as e:  # noqa: BLE001
    log.error("JARVIS: %s", e)
