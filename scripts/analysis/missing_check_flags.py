# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Checa: (1) confirmed_non_sc com Tc_K preenchido (o PROJECT §3 proibe Tc=0);
(2) quality_tier das linhas sem nenhuma propriedade; (3) n_structures."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["label_state", "source", "Tc_K", "Tc_censoring_L", "quality_tier",
        "n_structures", "has_cif", "lambda", "omega_log", "DOS_EF", "debye_T",
        "phonon_freq", "e_above_hull", "band_gap", "formation_energy", "magmom",
        "eps_static", "bulk_modulus", "shear_modulus", "family"]
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
         "bulk_modulus", "shear_modulus"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)

c = df[df["label_state"] == "confirmed_non_sc"]
tc = c["Tc_K"]
print("confirmed_non_sc:", len(c))
print("  Tc_K notna:", int(tc.notna().sum()), "| ==0:", int((tc == 0).sum()),
      "| <0:", int((tc < 0).sum()), "| >0:", int((tc > 0).sum()))
print("  exemplos:", tc.value_counts().head(10).to_dict())
print("  Tc_censoring_L notna:", int(c["Tc_censoring_L"].notna().sum()))
print("  L mediana:", float(c["Tc_censoring_L"].median()))
print("  fonte:", c["source"].value_counts().to_dict())

df["n_props"] = df[PROPS].notna().sum(axis=1)
zero = df[df["n_props"] == 0]
print()
print("sem nenhuma prop:", len(zero))
print("  quality_tier:", zero["quality_tier"].value_counts().to_dict())
print("  n_structures:", zero["n_structures"].value_counts().head(5).to_dict())
print()
print("tier global x n_props (mediana n_props por tier):")
print(df.groupby("quality_tier")["n_props"].agg(["count", "mean", "median"]).to_string())
print()
print("n_structures global:", df["n_structures"].value_counts().head(6).to_dict())
print("has_cif global:", int(df["has_cif"].sum()), "/", len(df))
