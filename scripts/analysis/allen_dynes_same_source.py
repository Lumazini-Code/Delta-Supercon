# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Recorte por MESMA FONTE para o baseline Allen-Dynes.

O merge guarda prop_sources com 'prop:prioridade' (5=jarvis_dft, 20=scquest,
23=cerqueira_hydride, ...). No regime completo lambda vem quase todo do scquest
e omega_log do JARVIS -> par misto. Aqui roda no canonical inteiro: agrupa por
(lambda_src, omega_log_src), conta, e calcula McMillan (mu*=0.1) nos grupos com
par da mesma fonte e no grupo misto, com MAE em log(Tc) e correlacao.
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
log = logging.getLogger("ad_same_source")

PRIO = {5: "jarvis_dft", 20: "scquest", 23: "cerqueira_hydride", 19: "uci",
        16: "jarvis_edos", 17: "phonondb", 18: "mp_phonon", 0: "mp_dump",
        1: "mp_train", 2: "mp_toolkit", 3: "oqmd_toolkit", 4: "alexandria",
        6: "aflow", 7: "gnome", 8: "omat24", 9: "3dsc_mp", 10: "3dsc_icsd",
        11: "foundry_superconductivity", 12: "supercon_mdr",
        13: "matbench_phonons", 14: "cod", 15: "aflow_debye", 21: "scdb",
        22: "htsc2025"}
COLS = ["Tc_K", "label_state", "lambda", "omega_log", "prop_sources",
        "family", "pressure_GPa", "source"]


def parse_src(s, prop):
    for tok in str(s).split(";"):
        if tok.startswith(prop + ":"):
            return int(tok.split(":")[1])
    return -1


def ad_tc(lam, wlog_K, mu=0.1):
    den = lam - mu * (1 + 0.62 * lam)
    out = np.full(len(lam), np.nan)
    ok = np.isfinite(lam) & np.isfinite(wlog_K) & (den > 0)
    out[ok] = (wlog_K[ok] / 1.2) * np.exp(-1.04 * (1 + lam[ok]) / den[ok])
    return out


def eval_group(g, label):
    lam = pd.to_numeric(g["lambda"], errors="coerce").to_numpy(float)
    wl = pd.to_numeric(g["omega_log"], errors="coerce").to_numpy(float)
    tc = pd.to_numeric(g["Tc_K"], errors="coerce").to_numpy(float)
    ok = np.isfinite(lam) & np.isfinite(wl) & (tc > 0)
    if ok.sum() == 0:
        log.info("%-28s sem linhas validas", label)
        return None
    lam, wl, tc = lam[ok], wl[ok], tc[ok]
    pred = ad_tc(lam, wl)
    p = np.isfinite(pred) & (pred > 0)
    if p.sum() == 0:
        log.info("%-28s nenhuma predicao valida (n=%d)", label, int(ok.sum()))
        return None
    lt = np.log(tc)
    mae = float(np.abs(np.log(pred[p]) - lt[p]).mean())
    r = float(np.corrcoef(np.log(pred[p]), lt[p])[0, 1]) if p.sum() > 2 else float("nan")
    base = float(np.abs(lt - lt.mean()).mean())
    log.info("%-28s n=%5d  MAE_logTc=%7.3f (baseline media %.3f)  corr=%+.3f  "
             "pred_med=%.1f  Tc_med=%.1f", label, int(p.sum()), mae, base, r,
             float(np.median(pred[p])), float(np.median(tc)))
    return {"n": int(p.sum()), "mae_logTc": mae, "baseline_mae": base,
            "corr": r, "pred_med": float(np.median(pred[p])),
            "tc_med": float(np.median(tc))}


def main():
    fs = HfFileSystem()
    files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
    parts = []
    for f in files:
        with fs.open(f, "rb") as fh:
            parts.append(pq.read_table(fh, columns=COLS).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    log.info("canonical linhas=%d", len(df))

    has_lw = df["lambda"].notna() & df["omega_log"].notna()
    log.info("com lambda e omega_log: %d", int(has_lw.sum()))
    d = df[has_lw & (pd.to_numeric(df["Tc_K"], errors="coerce") > 0)].copy()
    log.info("e com Tc>0: %d", len(d))

    d["lam_src_p"] = d["prop_sources"].map(lambda s: parse_src(s, "lambda"))
    d["wlog_src_p"] = d["prop_sources"].map(lambda s: parse_src(s, "omega_log"))
    d["tc_src_p"] = d["prop_sources"].map(lambda s: parse_src(s, "Tc_K"))
    d["lam_src"] = d["lam_src_p"].map(lambda p: PRIO.get(p, str(p)))
    d["wlog_src"] = d["wlog_src_p"].map(lambda p: PRIO.get(p, str(p)))
    d["tc_src"] = d["tc_src_p"].map(lambda p: PRIO.get(p, str(p)))

    log.info("pares (lambda_src, omega_log_src): %s",
             d.groupby(["lam_src", "wlog_src"]).size().sort_values(ascending=False).head(10).to_dict())
    log.info("Tc src: %s", d["tc_src"].value_counts().head(8).to_dict())

    out = {"canonical_rows": int(len(df)), "with_lw": int(has_lw.sum()),
           "with_lw_tc": int(len(d)), "groups": {}}

    # mesma fonte
    same = d[d["lam_src_p"] == d["wlog_src_p"]]
    log.info("")
    log.info("== MESMA FONTE: %d linhas", len(same))
    if len(same):
        for (ls, ws), g in same.groupby(["lam_src", "wlog_src"]):
            res = eval_group(g, "same %s/%s" % (ls, ws))
            if res:
                out["groups"]["same:%s" % ls] = res
        out["groups"]["same_total"] = eval_group(same, "same (todos)")

    # mista
    mixed = d[d["lam_src_p"] != d["wlog_src_p"]]
    log.info("")
    log.info("== MISTA: %d linhas", len(mixed))
    out["groups"]["mixed_total"] = eval_group(mixed, "mixed (todos)")
    for (ls, ws), g in mixed.groupby(["lam_src", "wlog_src"]):
        if len(g) >= 20:
            eval_group(g, "mixed %s/%s" % (ls, ws))

    # distribuição de omega_log por fonte (unidade/absurdo)
    log.info("")
    for src, g in d.groupby("wlog_src"):
        w = pd.to_numeric(g["omega_log"], errors="coerce")
        log.info("omega_log de %-12s n=%5d min=%8.2f q25=%7.1f med=%7.1f q75=%7.1f max=%8.1f" % (
            src, len(g), w.min(), w.quantile(.25), w.median(), w.quantile(.75), w.max()))

    # Tc de mesma fonte que lambda?
    log.info("")
    same_tc = d[d["lam_src_p"] == d["tc_src_p"]]
    log.info("lambda e Tc da mesma fonte: %d de %d", len(same_tc), len(d))
    out["same_tc"] = eval_group(same_tc, "lambda==Tc fonte") if len(same_tc) else None

    with open("/tmp/ad_same_source.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
