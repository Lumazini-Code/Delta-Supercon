# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "scikit-learn", "numpy"]
# ///
"""Curva de aprendizado do regime completo (Delta-Supercon-distilled).

Géron, cap. 4 "Learning Curves": treina em subconjuntos crescentes do treino
e plota o erro de treino e de validacao contra o tamanho. Se a curva de
validacao ainda cai no maior tamanho, falta dado; se plata o perto da curva
de treino, e underfitting e mais dados nao ajudam.

Alvo: log(Tc) das linhas com Tc (superconductor). Features: as 12 propiedades
numericas completas (log1p nas que sao positivas com cauda) + n_props (constante
aqui, entao sai). Modelo: Ridge (baseline linear) e RandomForest pequeno.
Metrica: MAE em log(Tc) (mesma unidade do MAPE do PREREG, sem o /y).

Sai um JSON com os pontos da curva + linhas de log estruturado.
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
log = logging.getLogger("curve")

RID = "Lumazini-Code/Delta-Supercon-distilled"
FEATS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
SIZES = [30, 60, 120, 240, 360, 480, 600, 790]
SEEDS = [0, 1, 2]
OUT = "/tmp/curve_learning.json"


def load():
    fs = HfFileSystem()
    parts = {}
    for split in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
            parts[split] = pq.read_table(fh, columns=FEATS + ["Tc_K", "label_state"]).to_pandas()
        log.info("split=%s linhas=%d sc=%d", split, len(parts[split]),
                 int((parts[split]["label_state"] == "superconductor").sum()))
    return parts


def xy(df):
    d = df[df["label_state"] == "superconductor"].copy()
    d = d[d["Tc_K"] > 0]
    X = d[FEATS].to_numpy(dtype=np.float64)
    y = np.log(d["Tc_K"].to_numpy(dtype=np.float64))
    return X, y


def main():
    t0 = time.monotonic()
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    parts = load()
    Xtr, ytr = xy(parts["train"])
    Xva, yva = xy(parts["val"])
    Xte, yte = xy(parts["test"])
    log.info("treino sc=%d val sc=%d test sc=%d", len(ytr), len(yva), len(yte))
    log.info("log(Tc) treino sd=%.3f val sd=%.3f test sd=%.3f",
             ytr.std(), yva.std(), yte.std())

    rng = np.random.default_rng(42)
    out = {"n_train_sc": int(len(ytr)), "n_val_sc": int(len(yva)),
           "n_test_sc": int(len(yte)), "sizes": SIZES, "points": []}

    for model_name in ("ridge", "rf"):
        for n in SIZES:
            if n > len(ytr):
                continue
            tr_err, va_err, te_err = [], [], []
            for seed in SEEDS:
                idx = rng.choice(len(ytr), size=n, replace=False)
                Xs, ys = Xtr[idx], ytr[idx]
                if model_name == "ridge":
                    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                else:
                    m = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                              max_depth=8, random_state=seed,
                                              n_jobs=-1)
                m.fit(Xs, ys)
                tr_err.append(float(np.abs(m.predict(Xs) - ys).mean()))
                va_err.append(float(np.abs(m.predict(Xva) - yva).mean()))
                te_err.append(float(np.abs(m.predict(Xte) - yte).mean()))
            pt = {"model": model_name, "n": int(n),
                  "train_mae": float(np.mean(tr_err)),
                  "val_mae": float(np.mean(va_err)),
                  "val_std": float(np.std(va_err)),
                  "test_mae": float(np.mean(te_err))}
            out["points"].append(pt)
            log.info("%s n=%3d train_mae=%.3f val_mae=%.3f+-%.3f test_mae=%.3f",
                     model_name, n, pt["train_mae"], pt["val_mae"], pt["val_std"],
                     pt["test_mae"])

    # baseline: media do treino (o mais burro possivel)
    base = float(np.abs(ytr.mean() - yva).mean())
    out["baseline_mean_val_mae"] = base
    log.info("baseline (media do treino) val_mae=%.3f", base)

    out["elapsed_s"] = time.monotonic() - t0
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    log.info("gravado %s", OUT)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
