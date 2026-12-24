# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "scikit-learn"]
# ///
"""Onde estao os rotulos por faixa de n_props, e o baseline 'so o padrao de
ausencia' (12 bits) para medir o atalho MNAR."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NUM = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
       "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
       "bulk_modulus", "shear_modulus"]
COLS = NUM + ["label_state", "family", "split", "Tc_K", "source"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
df["n_props"] = df[NUM].notna().sum(axis=1)

print("== crosstab n_props x label_state")
ct = pd.crosstab(df["n_props"], df["label_state"])
print(ct.to_string())
print()
print("== share dos supercondutores por faixa")
sc = df[df["label_state"] == "superconductor"]
print((sc["n_props"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict())

# baseline: so o padrao de ausencia (12 bits) prevendo superconductor
mask = df[NUM].notna().to_numpy().astype(np.int8)
y = (df["label_state"] == "superconductor").to_numpy()
for nome, sub in (("todos", slice(None)),
                  ("n_props>=9", df["n_props"].to_numpy() >= 9),
                  ("n_props>=8", df["n_props"].to_numpy() >= 8)):
    Xm = mask[sub]
    ys = y[sub]
    tr = (df["split"].to_numpy()[sub] == "train")
    if ys[tr].sum() == 0 or ys[~tr].sum() == 0:
        print(nome, "sem positivos suficientes")
        continue
    clf = LogisticRegression(max_iter=1000).fit(Xm[tr], ys[tr])
    p = clf.predict_proba(Xm[~tr])[:, 1]
    print("ausencia 12 bits -> %-11s train=%d (sc=%d) test=%d (sc=%d) AUC=%.3f" % (
        nome, tr.sum(), ys[tr].sum(), (~tr).sum(), ys[~tr].sum(),
        roc_auc_score(ys[~tr], p)))

# o mesmo so com n_props (1 numero)
for nome, sub in (("todos", slice(None)), ("n_props>=9", df["n_props"].to_numpy() >= 9)):
    X = df["n_props"].to_numpy()[sub].reshape(-1, 1).astype(float)
    ys = y[sub]
    tr = (df["split"].to_numpy()[sub] == "train")
    clf = LogisticRegression(max_iter=1000).fit(X[tr], ys[tr])
    p = clf.predict_proba(X[~tr])[:, 1]
    print("n_props (1 num) -> %-11s AUC=%.3f" % (nome, roc_auc_score(ys[~tr], p)))
