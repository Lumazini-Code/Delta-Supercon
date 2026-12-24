# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Conta Tc alta e por familia no canonical atual (pos-fix Tc=0)."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["label_state", "Tc_K", "has_cif", "family", "pressure_GPa"]
fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
tc = pd.to_numeric(df["Tc_K"], errors="coerce")
print("Tc>100:", int((tc > 100).sum()), "| Tc>150:", int((tc > 150).sum()),
      "| Tc>200:", int((tc > 200).sum()))
print("Tc>100 com CIF:", int(((tc > 100) & df["has_cif"]).sum()))
hy = df[df["family"] == "hydride"]
print("hydride n=%d comTc=%d comCIF=%d med_pressao=%s" % (
    len(hy), int((hy["label_state"] == "superconductor").sum()),
    int(hy["has_cif"].sum()),
    int(((hy["pressure_GPa"] > 0)).sum())))
print("pressure measured:", int((pd.to_numeric(df["pressure_GPa"], errors="coerce") > 0).sum()))
