# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "scikit-learn"]
# ///
"""Ablacao leave-one-out das 12 propriedades no RF sobre log(Tc) (161 sc).

Para cada propriedade: tira ela das 12 e mede o MAE 5-fold. Se o MAE sobe,
a propriedade carrega sinal; se fica igual, ela e redundante; se cai, ela
atrapalha. Tambem mede a correlacao de Spearman de cada uma com log(Tc).
"""
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("loo")

RID = "Lumazini-Code/Delta-Supercon-distilled"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]


def main():
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    fs = HfFileSystem()
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=PROPS + ["Tc_K", "label_state"]).to_pandas())
    df = pd.concat(fr, ignore_index=True)
    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].reset_index(drop=True)
    X = d[PROPS].to_numpy(dtype=np.float64)
    y = np.log(d["Tc_K"].to_numpy(dtype=np.float64))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    log.info("n=%d", len(y))

    def cv(cols):
        Xs = d[cols].to_numpy(dtype=np.float64)
        errs = []
        for tr, te in kf.split(y):
            Xt, Xe = Xs[tr].copy(), Xs[te].copy()
            mu = np.nanmean(Xt, axis=0)
            for A in (Xt, Xe):
                inds = np.where(np.isnan(A))
                A[inds] = np.take(mu, inds[1])
            m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                      max_depth=8, random_state=0, n_jobs=-1)
            m.fit(Xt, y[tr])
            errs.append(float(np.abs(m.predict(Xe) - y[te]).mean()))
        return float(np.mean(errs)), float(np.std(errs))

    full, full_sd = cv(PROPS)
    log.info("FULL 12 props: MAE=%.4f +- %.4f", full, full_sd)
    base = float(np.mean([np.abs(y[tr].mean() - y[te]).mean() for tr, te in kf.split(y)]))
    log.info("baseline media: %.4f", base)

    for p in PROPS:
        cols = [c for c in PROPS if c != p]
        m, s = cv(cols)
        rho = float(spearmanr(d[p].to_numpy(dtype=np.float64), y).statistic)
        log.info("sem %-16s MAE=%.4f (%+.4f) spearman=%+.3f", p, m, m - full, rho)


if __name__ == "__main__":
    main()
