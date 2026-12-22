#!/usr/bin/env python3
"""Baixa uma amostra da API do Materials Project (summary + phonon).

A chave vem de MP_API_KEY (nunca hardcoded). Salva JSONL em data/raw/mp/.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "mp"
OUT.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

TS = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = LOGS / f"fetch_mp-{TS}.jsonl"
log = logging.getLogger("fetch_mp")
log.setLevel(logging.DEBUG)
fh = logging.FileHandler(LOG_PATH)
fh.setFormatter(logging.Formatter("%(message)s"))
log.addHandler(fh)
sh = logging.StreamHandler(sys.stderr)
sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
log.addHandler(sh)


def jlog(level: str, **kw) -> None:
    log.log(getattr(logging, level),
            json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "level": level, **kw},
                       ensure_ascii=False))


KEY = os.environ.get("MP_API_KEY", "")
if not KEY:
    jlog("ERROR", event="no_key")
    sys.exit(1)

BASE = "https://api.materialsproject.org"
FIELDS = ("material_id,formula_pretty,formula_anonymous,chemsys,elements,nelements,"
          "nsites,volume,density,band_gap,is_metal,is_magnetic,total_magnetization,"
          "formation_energy_per_atom,energy_per_atom,energy_above_hull,is_stable,"
          "symmetry,phonon_IDs,has_props,deprecated")


def get(path: str, params: dict) -> dict:
    url = f"{BASE}{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"X-API-KEY": KEY,
                                               "User-Agent": "delta-supercon/0.1 (dataset survey)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> None:
    jlog("INFO", event="run_start", log=str(LOG_PATH))
    # 1. summary: 2000 materiais
    rows, total = [], None
    for offset in range(0, 2000, 1000):
        d = get("/materials/summary/", {"_limit": 1000, "_skip": offset, "_fields": FIELDS})
        total = d["meta"]["total_doc"]
        rows.extend(d["data"])
        jlog("INFO", event="summary_page", offset=offset, got=len(d["data"]), total=total)
        time.sleep(0.5)
    p = OUT / "summary_sample.jsonl"
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    jlog("INFO", event="summary_done", rows=len(rows), total=total, path=str(p))

    # 2. phonon: 200 registros
    d = get("/materials/phonon/", {"_limit": 200,
                                   "_fields": "identifier,formula_pretty,nsites,elements,"
                                              "phonon_method,epsilon_static,born,volume,density"})
    p2 = OUT / "phonon_sample.jsonl"
    with p2.open("w") as f:
        for r in d["data"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    jlog("INFO", event="phonon_done", rows=len(d["data"]),
         total=d["meta"]["total_doc"], path=str(p2))
    jlog("INFO", event="run_done")


if __name__ == "__main__":
    main()
