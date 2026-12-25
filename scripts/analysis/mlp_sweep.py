# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "scikit-learn"]
# ///
"""Varredura de MLP na torre 2 (12 escalares, sem composicao) para nao culpar o
descritor por um MLP mal ajustado. Mesmo 5-fold CV nos 161, MAE em log(Tc)."""
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("mlp_sweep")

RID = "Lumazini-Code/Delta-Supercon-distilled"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]


def main():
    from sklearn.model_selection import KFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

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
    base = float(np.mean([np.abs(y[tr].mean() - y[te]).mean() for tr, te in kf.split(y)]))
    log.info("n=%d baseline=%.4f", len(y), base)

    cfgs = [
        ("mlp 64-32", (64, 32), 0.0),
        ("mlp 32-16", (32, 16), 0.0),
        ("mlp 32-16 l2=1e-2", (32, 16), 1e-2),
        ("mlp 32-16 l2=1e-1", (32, 16), 1e-1),
        ("mlp 16 l2=1e-1", (16,), 1e-1),
        ("mlp 16 l2=1.0", (16,), 1.0),
    ]
    for name, hid, l2 in cfgs:
        errs = []
        for tr, te in kf.split(y):
            m = make_pipeline(StandardScaler(),
                              MLPRegressor(hidden_layer_sizes=hid, alpha=l2,
                                           max_iter=3000, random_state=0,
                                           learning_rate_init=1e-3))
            m.fit(X[tr], y[tr])
            errs.append(float(np.abs(m.predict(X[te]) - y[te]).mean()))
        log.info("%-22s MAE=%.4f +- %.4f", name, float(np.mean(errs)),
                 float(np.std(errs)))


if __name__ == "__main__":
    main()
