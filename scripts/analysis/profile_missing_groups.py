# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Perfil das linhas por numero de propriedades preenchidas (12 = completo).
Quais colunas faltam em cada faixa (11, 10, 9 props) e se essas linhas tem
rotulo (Tc / confirmed_non_sc)."""
import json
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

NUM = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
       "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
       "bulk_modulus", "shear_modulus"]
COLS = NUM + ["label_state", "family", "has_cif", "Tc_K", "source", "split",
              "Tc_censoring_L"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
print("linhas", len(df))

df["n_props"] = df[NUM].notna().sum(axis=1)
print()
print("histograma n_props:", df["n_props"].value_counts().sort_index().to_dict())

for k in (12, 11, 10, 9, 8):
    g = df[df["n_props"] == k]
    tc = g["Tc_K"].notna().sum()
    sc = (g["label_state"] == "superconductor").sum()
    cns = (g["label_state"] == "confirmed_non_sc").sum()
    print()
    print("== n_props=%d  linhas=%d  sc=%d  nonsc=%d  Tc_mediana=%s" % (
        k, len(g), sc, cns,
        (round(float(g["Tc_K"].median()), 2) if tc else None)))
    if k < 12:
        miss = g[NUM].isna().apply(lambda s: s.mean(), axis=0)
        miss = miss[miss > 0].sort_values(ascending=False)
        print("   % faltando por coluna:", {c: round(float(v)*100, 1) for c, v in miss.items()})
    print("   familia:", g["family"].value_counts().head(6).to_dict())
    print("   fonte:", g["source"].value_counts().head(4).to_dict())

# combinacao exata de colunas faltantes para as faixas 11, 10, 9
for k in (11, 10, 9):
    g = df[df["n_props"] == k]
    combos = Counter()
    for _, row in g[NUM].isna().iterrows():
        combos[tuple(sorted(NUM[i] for i, v in enumerate(row) if v))] += 1
    print()
    print("== combinacoes faltando em n_props=%d (top 8):" % k)
    for combo, n in combos.most_common(8):
        print("   ", n, "->", list(combo))
