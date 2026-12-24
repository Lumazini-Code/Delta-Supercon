# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "scikit-learn", "numpy"]
# ///
"""Curva de aprendizado com validacao cruzada sobre os 161 supercondutores do
regime completo, mais um nulo de permutacao.

A curva anterior (treino 125 sc / val 18) tem 3 pontos e val ruidoso.
Aqui: 5-fold CV sobre todos os 161, tamanhos ate 128 de treino por fold,
modelo RF pequeno e Ridge, metrica MAE em log(Tc). O nulo embaralha os
rotulos: se o erro nao volta ao do baseline, ha vazamento.
"""
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("curve_cv")

RID = "Lumazini-Code/Delta-Supercon-distilled"
FEATS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
SIZES = [20, 40, 60, 80, 100, 120]


def main():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.monotonic()
    fs = HfFileSystem()
    frames = []
    for split in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
            frames.append(pq.read_table(fh, columns=FEATS + ["Tc_K", "label_state"]).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)]
    X = d[FEATS].to_numpy(dtype=np.float64)
    y = np.log(d["Tc_K"].to_numpy(dtype=np.float64))
    log.info("sc total=%d log(Tc) sd=%.3f", len(y), y.std())

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(0)
    out = {"n_sc": int(len(y)), "sd_log_tc": float(y.std()), "points": []}

    def build(name):
        if name == "ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                     max_depth=8, random_state=0, n_jobs=-1)

    for name in ("ridge", "rf"):
        for n in SIZES:
            errs, base_errs = [], []
            for tr_idx, te_idx in kf.split(X):
                sel = rng.choice(tr_idx, size=min(n, len(tr_idx)), replace=False)
                m = build(name).fit(X[sel], y[sel])
                errs.append(float(np.abs(m.predict(X[te_idx]) - y[te_idx]).mean()))
                base_errs.append(float(np.abs(y[sel].mean() - y[te_idx]).mean()))
            pt = {"model": name, "n": int(n),
                  "val_mae": float(np.mean(errs)),
                  "val_std": float(np.std(errs)),
                  "baseline_mae": float(np.mean(base_errs))}
            out["points"].append(pt)
            log.info("%s n=%3d cv_mae=%.3f+-%.3f baseline=%.3f", name, n,
                     pt["val_mae"], pt["val_std"], pt["baseline_mae"])

    # nulo: embaralha os rotulos e repete com n=120
    perm = []
    for s in range(5):
        yp = np.random.default_rng(100 + s).permutation(y)
        errs = []
        for tr_idx, te_idx in kf.split(X):
            sel = rng.choice(tr_idx, size=min(120, len(tr_idx)), replace=False)
            m = build("rf").fit(X[sel], yp[sel])
            errs.append(float(np.abs(m.predict(X[te_idx]) - yp[te_idx]).mean()))
        perm.append(float(np.mean(errs)))
    out["null_rf_n120"] = {"mean": float(np.mean(perm)), "std": float(np.std(perm))}
    log.info("nulo (rotulos embaralhados) rf n=120: %.3f +- %.3f", np.mean(perm), np.std(perm))

    out["elapsed_s"] = time.monotonic() - t0
    with open("/tmp/learning_curve_cv.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
