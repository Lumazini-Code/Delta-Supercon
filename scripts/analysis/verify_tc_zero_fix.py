# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Verifica no canonical que Tc_K == 0 sumiu e que os rotulos/censura ficaram."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["label_state", "Tc_K", "Tc_censoring_L", "source", "family", "has_cif"]
fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
tc = pd.to_numeric(df["Tc_K"], errors="coerce")
L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
print("linhas", len(df))
print("Tc_K notna:", int(tc.notna().sum()))
print("  >0:", int((tc > 0).sum()), "| ==0:", int((tc == 0).sum()), "| <0:", int((tc < 0).sum()))
print("min Tc:", float(tc.min()), "| max Tc:", float(tc.max()))
print("label_state:", df["label_state"].value_counts().to_dict())
print("L notna:", int(L.notna().sum()), "| L mediana:", float(L.median()))
print()
print("crosstab label x (Tc>0, L>0):")
print(pd.crosstab(df["label_state"], pd.cut(tc.fillna(-1), [-2, 0, 1e9], labels=["tc_ausente_ou_zero", "tc_positivo"]), dropna=False).to_string())
print("confirmed_non_sc com L>0:", int(((df["label_state"] == "confirmed_non_sc") & (L > 0)).sum()))
print("superconductor com Tc<=0:", int(((df["label_state"] == "superconductor") & (tc <= 0)).sum()))
print("has_cif:", int(df["has_cif"].sum()))
