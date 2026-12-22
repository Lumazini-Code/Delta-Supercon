#!/usr/bin/env python3
"""Baixa os arquivos completos dos datasets pequenos e uma fatia dos grandes.

Objetivo: ter dados suficientes para desenhar o processamento (dedupe, familia,
censura, splits) sem baixar tudo. Cada arquivo baixado ganha sha256 e tamanho
em data/raw/MANIFEST.json; o log vai para logs/fetch_raw-<ts>.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOGS = ROOT / "logs"
RAW.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = LOGS / f"fetch_raw-{TS}.jsonl"

log = logging.getLogger("fetch_raw")
log.setLevel(logging.DEBUG)
_fh = logging.FileHandler(LOG_PATH)
_fh.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(_fh)
_sh = logging.StreamHandler(sys.stderr)
_sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
log.addHandler(_sh)


def jlog(level: str, **kw) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "level": level, **kw}
    log.log(getattr(logging, level), json.dumps(rec, ensure_ascii=False))


UA = {"User-Agent": "delta-supercon/0.1 (dataset survey)"}

# (nome local, url, esperado_bytes_aprox)
TARGETS = [
    # ── SuperCon (MDR/NIMS) ────────────────────────────────────────────────
    ("supercon/20240322_MDR_OAndM.txt",
     "https://mdr.nims.go.jp/filesets/2347b413-9c15-43b7-90e6-41fe9243b1a5/download", 19_875_381),
    ("supercon/240322_MDR_Organic.txt",
     "https://mdr.nims.go.jp/filesets/49478e0b-34d6-4d74-8c42-95fb468f6b04/download", 1_745),
    # ── 3DSC (Figshare) ────────────────────────────────────────────────────
    ("3dsc/3DSC_MP.tar.gz",
     "https://ndownloader.figshare.com/files/43042882", 4_521_898),
    ("3dsc/3DSC_ICSD_only_IDs.csv",
     "https://ndownloader.figshare.com/files/43042909", 3_432_596),
    # ── Hugging Face: pequenos (completos) ─────────────────────────────────
    ("hf/matbench_phonons_train.parquet",
     "https://huggingface.co/datasets/nimashoghi/matbench_phonons_fold0/resolve/main/data/train-00000-of-00001.parquet", 155_875),
    ("hf/matbench_phonons_test.parquet",
     "https://huggingface.co/datasets/nimashoghi/matbench_phonons_fold0/resolve/main/data/test-00000-of-00001.parquet", 43_470),
    ("hf/aflow_debye.parquet",
     "https://huggingface.co/datasets/foundry-ml/dataset_debyet_aflow/resolve/main/data/train-00000-of-00001.parquet", 79_791),
    ("hf/foundry_superconductivity.parquet",
     "https://huggingface.co/datasets/foundry-ml/superconductivity_v1-1/resolve/main/data/train-00000-of-00001.parquet", 317_285),
    ("hf/osc_active_challenge.csv",
     "https://huggingface.co/datasets/FINAL-Bench/OSC-Superconductor/resolve/main/active_challenge.csv", 260_252),
    ("hf/osc_candidates.csv",
     "https://huggingface.co/datasets/FINAL-Bench/OSC-Superconductor/resolve/main/candidates.csv", 1_004_809),
    # ── Hugging Face: grandes (uma fatia) ──────────────────────────────────
    ("hf/alexandria_shard0.parquet",
     "https://huggingface.co/datasets/atom-int-team/alexandria/resolve/main/data/train-00000-of-00030.parquet", 137_463_972),
    ("hf/jarvis_co_0.parquet",
     "https://huggingface.co/datasets/colabfit/JARVIS_Materials_Project_84K/resolve/main/co/co_0.parquet", 456_958_564),
    ("hf/mp_toolkits.tar.gz",
     "https://huggingface.co/datasets/materials-toolkits/materials-project/resolve/main/materials-project.tar.gz", 38_735_048),
    ("hf/oqmd_toolkits.tar.gz",
     "https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/oqmd.tar.gz", 65_561_783),
    ("hf/oqmd_all_index.parquet",
     "https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/all_index.parquet", 18_746_337),
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, url: str, expected: int) -> dict:
    dest = RAW / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected:
        jlog("INFO", event="skip_exists", name=name, bytes=dest.stat().st_size)
        return {"name": name, "url": url, "bytes": dest.stat().st_size,
                "sha256": sha256_of(dest), "skipped": True}
    t0 = time.time()
    jlog("INFO", event="download_start", name=name, url=url, expected_bytes=expected)
    req = urllib.request.Request(url, headers=UA)
    total = 0
    with urllib.request.urlopen(req, timeout=600) as r, dest.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
            if total % (50 << 20) < (1 << 20):
                jlog("DEBUG", event="progress", name=name, bytes=total)
    dt = time.time() - t0
    digest = sha256_of(dest)
    jlog("INFO", event="download_done", name=name, bytes=total,
         seconds=round(dt, 1), sha256=digest)
    return {"name": name, "url": url, "bytes": total, "sha256": digest,
            "seconds": round(dt, 1), "skipped": False}


def main() -> None:
    jlog("INFO", event="run_start", targets=len(TARGETS), log=str(LOG_PATH))
    manifest = []
    for name, url, expected in TARGETS:
        try:
            manifest.append(download(name, url, expected))
        except Exception as e:  # noqa: BLE001
            jlog("ERROR", event="download_failed", name=name, url=url,
                 error=f"{type(e).__name__}: {e}")
            manifest.append({"name": name, "url": url, "error": str(e)})
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    ok = sum(1 for m in manifest if "error" not in m)
    jlog("INFO", event="run_done", ok=ok, failed=len(manifest) - ok,
         total_bytes=sum(m.get("bytes", 0) for m in manifest))


if __name__ == "__main__":
    main()
