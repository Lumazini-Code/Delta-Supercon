#!/usr/bin/env python3
"""Baixa as primeiras linhas de cada dataset candidato para data/samples/.

Cada amostra vira um CSV (50 linhas) + um JSON com o esquema (colunas, tipos,
contagem total quando disponível). O manifesto fica em data/samples/MANIFEST.md.
"""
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
OUT.mkdir(parents=True, exist_ok=True)

N_ROWS = 50
UA = {"User-Agent": "delta-supercon/0.1 (dataset survey)"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("fetch_samples")

manifest: list[dict] = []


def fetch(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save(name: str, df: pd.DataFrame, source: str, note: str = "") -> None:
    df = df.head(N_ROWS)
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    info = {
        "name": name,
        "source": source,
        "rows_sampled": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "note": note,
    }
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    manifest.append(info)
    log.info("%s: %d linhas, %d colunas -> %s", name, len(df), len(df.columns), path)


def sample_text(name: str, text: str, source: str, sep: str | None = None,
                note: str = "") -> None:
    lines = text.splitlines()
    head = "\n".join(lines[:N_ROWS + 1])
    (OUT / f"{name}.head.txt").write_text(head)
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines[:2000])), sep=sep, nrows=N_ROWS,
                         comment=None, on_bad_lines="skip")
        save(name, df, source, note)
    except Exception as e:  # noqa: BLE001
        log.warning("%s: nao parseou como csv (%s); so o head foi salvo", name, e)
        manifest.append({"name": name, "source": source, "note": f"raw head only: {e}"})


def main() -> None:
    # ── 1. SuperCon (MDR/NIMS) ──────────────────────────────────────────────
    try:
        url = "https://mdr.nims.go.jp/filesets/2347b413-9c15-43b7-90e6-41fe9243b1a5/download"
        raw = fetch(url)
        log.info("SuperCon: %d bytes", len(raw))
        sample_text("supercon_mdr_oandm", raw.decode("utf-8", "replace"), url,
                    note="SuperCon MDR 2024-03-22, oxide+metal")
    except Exception as e:  # noqa: BLE001
        log.error("SuperCon falhou: %s", e)

    # ── 2. 3DSC_MP (Figshare tar.gz) ────────────────────────────────────────
    try:
        url = "https://ndownloader.figshare.com/files/43042882"
        raw = fetch(url)
        log.info("3DSC_MP: %d bytes", len(raw))
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            names = tf.getnames()
            log.info("3DSC_MP conteudo: %s", names[:10])
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith((".csv", ".json", ".txt")):
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    txt = f.read().decode("utf-8", "replace")
                    sample_text("3dsc_mp_" + Path(m.name).stem, txt, url,
                                note=f"3DSC_MP membro {m.name}")
                    break
    except Exception as e:  # noqa: BLE001
        log.error("3DSC_MP falhou: %s", e)

    # ── 3. 3DSC_ICSD (Figshare csv) ─────────────────────────────────────────
    try:
        url = "https://ndownloader.figshare.com/files/43042909"
        raw = fetch(url)
        log.info("3DSC_ICSD: %d bytes", len(raw))
        sample_text("3dsc_icsd_ids", raw.decode("utf-8", "replace"), url,
                    note="3DSC_ICSD only Tc and ICSD IDs")
    except Exception as e:  # noqa: BLE001
        log.error("3DSC_ICSD falhou: %s", e)

    # ── 4. Hugging Face: parquets via duckdb hf:// ──────────────────────────
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    hf_sources = {
        "alexandria": "hf://datasets/atom-int-team/alexandria/data/train-*.parquet",
        "oqmd_index": "hf://datasets/materials-toolkits/oqmd/all_index.parquet",
        "jarvis_mp_84k": "hf://datasets/colabfit/JARVIS_Materials_Project_84K/**/*.parquet",
        "matbench_phonons": "hf://datasets/nimashoghi/matbench_phonons_fold0/**/*.parquet",
        "aflow_debye": "hf://datasets/foundry-ml/dataset_debyet_aflow/**/*.parquet",
        "osc_superconductor": "hf://datasets/FINAL-Bench/OSC-Superconductor/**/*.parquet",
        "supercon_harbor": "hf://datasets/kilian-group/supercon-harbor-tasks/**/*.parquet",
        "foundry_superconductivity": "hf://datasets/foundry-ml/superconductivity_v1-1/data/train-*.parquet",
    }
    for name, glob in hf_sources.items():
        try:
            df = con.execute(f"SELECT * FROM read_parquet('{glob}') LIMIT {N_ROWS}").df()
            total = con.execute(f"SELECT COUNT(*) FROM read_parquet('{glob}')").fetchone()[0]
            save(name, df, glob, note=f"total_rows={total}")
        except Exception as e:  # noqa: BLE001
            log.error("%s falhou: %s", name, e)

    # ── 5. MP e OQMD: tar.gz do Hub (estruturas) ────────────────────────────
    for name, url in {
        "mp_toolkits": "https://huggingface.co/datasets/materials-toolkits/materials-project/resolve/main/materials-project.tar.gz",
        "oqmd_toolkits": "https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/oqmd.tar.gz",
    }.items():
        try:
            raw = fetch(url, timeout=600)
            log.info("%s: %d bytes", name, len(raw))
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                names = tf.getnames()
                log.info("%s conteudo: %s", name, names[:10])
                for m in tf.getmembers():
                    if m.isfile() and m.name.lower().endswith((".csv", ".json", ".jsonl", ".txt")):
                        f = tf.extractfile(m)
                        if f is None:
                            continue
                        txt = f.read().decode("utf-8", "replace")
                        sample_text(name + "_" + Path(m.name).stem, txt, url,
                                    note=f"membro {m.name}")
                        break
        except Exception as e:  # noqa: BLE001
            log.error("%s falhou: %s", name, e)

    # ── 6. UCI Superconductivity (Hamidieh) ────────────────────────────────
    try:
        url = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
        raw = fetch(url)
        import zipfile
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            log.info("UCI conteudo: %s", zf.namelist())
            for n in zf.namelist():
                if n.endswith(".csv"):
                    txt = zf.read(n).decode("utf-8", "replace")
                    sample_text("uci_" + Path(n).stem, txt, url, note=n)
    except Exception as e:  # noqa: BLE001
        log.error("UCI falhou: %s", e)

    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("manifesto com %d entradas", len(manifest))


if __name__ == "__main__":
    main()
