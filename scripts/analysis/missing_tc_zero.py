# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Fecha a contagem de Tc: quantas linhas tem Tc_K > 0, quantas == 0, por
label_state; e se tc_stats.count=21716 bate com algo."""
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

tc = df["Tc_K"]
print("Tc_K notna:", int(tc.notna().sum()))
print("  >0:", int((tc > 0).sum()), "| ==0:", int((tc == 0).sum()), "| <0:", int((tc < 0).sum()))
print("crosstab label_state x (Tc notna, ==0, >0):")
df["tc_state"] = "ausente"
df.loc[tc == 0, "tc_state"] = "zero"
df.loc[tc > 0, "tc_state"] = "positivo"
print(pd.crosstab(df["label_state"], df["tc_state"]).to_string())
print()
print("superconductor com Tc==0 ou negativo:", int(((df["label_state"] == "superconductor") & (tc <= 0)).sum()))
print("unidentified com Tc>0:", int(((df["label_state"] == "unidentified") & (tc > 0)).sum()))
print("unidentified com Tc==0:", int(((df["label_state"] == "unidentified") & (tc == 0)).sum()))
print("zeros por fonte:", df[df["tc_state"] == "zero"]["source"].value_counts().to_dict())
print("zeros Tc_censoring_L notna:", int(df[(df["tc_state"] == "zero")]["Tc_censoring_L"].notna().sum()), "/", int((df["tc_state"]=="zero").sum()))
