# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "scikit-learn"]
# ///
"""Mede o que existe para prever propriedades fisicas (lambda, omega_log,
DOS_EF, debye_T, phonon_freq) no canonical, com CIF, e se ha sinal.

Pergunta: o alvo primario deveria ser o perfil fisico em vez de Tc? Antes de
treinar, medir: (a) quantas linhas tem cada propriedade com CIF; (b) se um
modelo tabular simples (as outras propriedades) prevê melhor que a media.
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
log = logging.getLogger("phys")

PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
REPO = "Lumazini-Code/delta-supercon"


def main():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/" + REPO + "/canonical/**/*.parquet"))
    log.info("shards=%d", len(files))
    rows = []
    for f in files:
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=PROPS + ["has_cif", "label_state"])
        d = t.to_pandas()
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    log.info("linhas=%d com_cif=%d", len(df), int(df["has_cif"].sum()))

    for p in PROPS:
        v = df[p]
        n = int(v.notna().sum())
        nc = int((v.notna() & df["has_cif"]).sum())
        log.info("%-16s total=%7d (%.2f%%) com_cif=%7d", p, n,
                 100 * n / len(df), nc)

    # sinal: prever cada propriedade fisica a partir das outras (tabulares)
    for target in ["lambda", "omega_log", "DOS_EF", "debye_T"]:
        sub = df[df[target].notna() & df["has_cif"]].copy()
        if len(sub) < 50:
            log.info("%s: n=%d, sem sinal a medir", target, len(sub))
            continue
        feats = [p for p in PROPS if p != target]
        X = sub[feats].to_numpy(dtype=np.float64)
        y = sub[target].to_numpy(dtype=np.float64)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        # imputa mediana para o RF
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isfinite(X), X, med)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        errs, bases = [], []
        for tr, te in kf.split(X):
            m = RandomForestRegressor(n_estimators=100, min_samples_leaf=3,
                                      max_depth=8, random_state=0, n_jobs=-1)
            m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            errs.append(np.abs(pred - y[te]).mean())
            bases.append(np.abs(y[te] - y[tr].mean()).mean())
        log.info("%s: n=%d MAE=%.4f base=%.4f (%.0f%% do baseline)",
                 target, len(y), float(np.mean(errs)), float(np.mean(bases)),
                 100 * float(np.mean(errs)) / max(float(np.mean(bases)), 1e-9))


if __name__ == "__main__":
    main()
