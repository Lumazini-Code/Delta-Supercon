# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "scikit-learn",
#                "pymatgen", "torch"]
# ///
"""Passo 4 do PROJECT 9: torre 2 sozinha (MLP sobre os escalares, sem composicao).

Pergunta: um MLP sobre os 12 escalares fisicos (sem composicao) ja supera o
baseline so-composicao? Se nao, o problema e o descritor, nao a arquitetura.

Tambem fecha os pre-requisitos do PREREG 7:
  - congela o split em data/processed/split.json (material_id -> split);
  - calcula o MAPE em log(Tc) do baseline so-composicao (o gate so tem MAE em K);
  - calcula o baseline "maioria por familia" para alta-Tc (Tc >= 77 K).

Protocolo: 5-fold CV nos 161 supercondutores do Delta-Supercon-distilled
(KFold shuffle seed 42), MAE em log(Tc), baseline = media do treino do fold.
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
log = logging.getLogger("tower2")

RID = "Lumazini-Code/Delta-Supercon-distilled"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
COLS = PROPS + ["Tc_K", "label_state", "formula_reduced", "structure_cif",
                "material_id", "split", "family"]


def load():
    fs = HfFileSystem()
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=COLS).to_pandas())
    return pd.concat(fr, ignore_index=True)


def freeze_split(df):
    """Pre-requisito PREREG 7: congela material_id -> split em arquivo."""
    m = {str(r["material_id"]): str(r["split"]) for _, r in df.iterrows()}
    out = {"n": len(m), "seed": 42,
           "source": "Delta-Supercon-distilled (split do canonical)",
           "split": m}
    with open("data/processed/split.json", "w") as fh:
        json.dump(out, fh, indent=0, sort_keys=True)
    log.info("split congelado: %d material_id em data/processed/split.json", len(m))
    return m


def main():
    from pymatgen.core import Composition, Element
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t0 = time.monotonic()
    df = load()
    log.info("distilled=%d", len(df))
    freeze_split(df)

    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].copy()
    d = d.reset_index(drop=True)
    y = np.log(d["Tc_K"].to_numpy(dtype=np.float64))
    log.info("sc=%d sd_log_tc=%.3f", len(y), y.std())

    # ---- baseline so-composicao (118 fracoes elementares) + MAPE em log(Tc)
    elems = [e.symbol for e in Element]
    comp = np.zeros((len(d), len(elems)), dtype=np.float64)
    for i, f in enumerate(d["formula_reduced"]):
        try:
            c = Composition(f)
            for k, v in c.fractional_composition.get_el_amt_dict().items():
                if k in elems:
                    comp[i, elems.index(k)] = v
        except Exception:
            pass
    props = d[PROPS].to_numpy(dtype=np.float64)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    base_errs = [float(np.abs(y[tr].mean() - y[te]).mean()) for tr, te in kf.split(y)]
    base_mae = float(np.mean(base_errs))
    log.info("baseline (media) MAE=%.4f", base_mae)

    def cv_mae(X, model_fn):
        errs = []
        for tr, te in kf.split(y):
            Xt, Xe = X[tr].copy(), X[te].copy()
            mu = np.nanmean(Xt, axis=0)
            for A in (Xt, Xe):
                inds = np.where(np.isnan(A))
                A[inds] = np.take(mu, inds[1])
            m = model_fn().fit(Xt, y[tr])
            errs.append(float(np.abs(m.predict(Xe) - y[te]).mean()))
        return float(np.mean(errs)), float(np.std(errs))

    def rf():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                     max_depth=8, random_state=0, n_jobs=-1)

    comp_mae, comp_std = cv_mae(comp, rf)
    log.info("baseline so-composicao (RF 118 fracoes): MAE=%.4f +- %.4f",
             comp_mae, comp_std)

    # ---- torre 2 sozinha: MLP sobre os 12 escalares, sem composicao
    def mlp():
        return make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=(64, 32),
                                          max_iter=2000, random_state=0,
                                          early_stopping=False,
                                          learning_rate_init=1e-3))

    t2_mae, t2_std = cv_mae(props, mlp)
    log.info("torre 2 sozinha (MLP 12 escalares, sem composicao): MAE=%.4f +- %.4f",
             t2_mae, t2_std)
    # controle: RF nos mesmos 12 escalares (ja medido: 0.893)
    rf_mae, rf_std = cv_mae(props, rf)
    log.info("controle RF 12 escalares: MAE=%.4f +- %.4f", rf_mae, rf_std)

    # ---- baseline maioria por familia para alta-Tc (Tc >= 77 K)
    hi = (d["Tc_K"].to_numpy() >= 77).astype(int)
    fam = d["family"].astype(str).to_numpy()
    log.info("alta-Tc (>=77K): %d positivos de %d", int(hi.sum()), len(hi))
    # maioria por familia: prever 1 se a familia tem maioria de alta-Tc no treino
    accs = []
    for tr, te in kf.split(y):
        maj = {}
        for f in np.unique(fam[tr]):
            sel = tr[fam[tr] == f]
            maj[f] = int(hi[sel].mean() >= 0.5) if len(sel) else 0
        pred = np.array([maj.get(f, 0) for f in fam[te]])
        accs.append(float((pred == hi[te]).mean()))
    log.info("baseline maioria-por-familia alta-Tc: acuracia=%.4f (positivos=%d)",
             float(np.mean(accs)), int(hi.sum()))

    out = {"n_sc": int(len(y)), "sd_log_tc": float(y.std()),
           "baseline_media": base_mae,
           "baseline_composicao": {"mae": comp_mae, "std": comp_std, "dim": comp.shape[1]},
           "torre2_mlp": {"mae": t2_mae, "std": t2_std, "dim": props.shape[1]},
           "controle_rf_props": {"mae": rf_mae, "std": rf_std},
           "alta_tc": {"positivos": int(hi.sum()),
                       "maioria_familia_acc": float(np.mean(accs))},
           "elapsed_s": time.monotonic() - t0}
    with open("/tmp/tower2_alone.json", "w") as fh:
        json.dump(out, fh, indent=1)
    log.info("concluido em %.0fs", time.monotonic() - t0)


if __name__ == "__main__":
    main()
