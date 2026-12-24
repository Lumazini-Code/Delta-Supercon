# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Baseline Allen-Dynes (McMillan) nos 161 supercondutores do regime completo.

ARCHITECTURE.md dizia que o baseline Allen-Dynes 'nao e calculavel sem lambda e
omega_log'. Agora os 1.088 tem os dois. Formula (mu*=0.1, f1=f2=1):
  Tc = (wlog/1.2) * exp(-1.04(1+lam) / (lam - mu*(1+0.62*lam)))
Unidades: omega_log no canonical pode estar em K ou cm^-1; o script testa as
duas hipoteses (K, e cm^-1 -> K por 1.4388) e reporta MAE em log(Tc).
"""
import json
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("allen_dynes")

RID = "Lumazini-Code/Delta-Supercon-distilled"
COLS = ["Tc_K", "label_state", "lambda", "omega_log", "family", "source",
        "prop_sources", "spacegroup"]


def ad_tc(lam, wlog_K, mu=0.1):
    den = lam - mu * (1 + 0.62 * lam)
    out = np.full_like(lam, np.nan, dtype=float)
    ok = (lam > mu) & np.isfinite(lam) & np.isfinite(wlog_K)
    out[ok] = (wlog_K[ok] / 1.2) * np.exp(-1.04 * (1 + lam[ok]) / den[ok])
    return out


def main():
    fs = HfFileSystem()
    frames = []
    for split in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
            frames.append(pq.read_table(fh, columns=COLS).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    log.info("linhas=%d", len(df))

    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].copy()
    lam = d["lambda"].to_numpy(float)
    wl = d["omega_log"].to_numpy(float)
    tc = d["Tc_K"].to_numpy(float)
    lt = np.log(tc)
    log.info("sc=%d  lambda mediana=%.2f  omega_log mediana=%.0f  Tc mediana=%.2f",
             len(d), np.nanmedian(lam), np.nanmedian(wl), np.nanmedian(tc))

    # de onde vem lambda/omega_log (prop_sources)
    ps = d["prop_sources"].astype(str)
    vals = {}
    for v in ps:
        for tok in v.split(";"):
            if tok.startswith("lambda") or tok.startswith("omega_log"):
                vals[tok] = vals.get(tok, 0) + 1
    log.info("prop_sources lambda/omega_log: %s", json.dumps(vals))

    for name, wlog_K in (("omega_log como K", wl), ("omega_log como cm^-1", wl * 1.4388)):
        pred = ad_tc(lam, wlog_K)
        ok = np.isfinite(pred) & (pred > 0)
        if ok.sum() == 0:
            log.info("%s: nenhum pred valido", name)
            continue
        mae = float(np.abs(np.log(pred[ok]) - lt[ok]).mean())
        med = float(np.median(np.abs(np.log(pred[ok]) - lt[ok])))
        log.info("%-22s n=%d  MAE_logTc=%.3f  mediana|erro|=%.3f  pred mediana=%.1f",
                 name, int(ok.sum()), mae, med, float(np.median(pred[ok])))
        # correlação em log
        r = float(np.corrcoef(np.log(pred[ok]), lt[ok])[0, 1])
        log.info("   correlacao log(pred) x log(Tc): %.3f", r)

    base = float(np.abs(lt - lt.mean()).mean())
    log.info("baseline (media de log Tc) MAE=%.3f  sd=%.3f", base, lt.std())
    log.info("por familia (Tc mediana): %s",
             d.groupby("family")["Tc_K"].median().round(2).to_dict())


if __name__ == "__main__":
    main()
