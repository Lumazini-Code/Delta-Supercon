# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Supercondutores por familia: n, com CIF, com Tc alta; e a familia organic."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["label_state", "family", "has_cif", "Tc_K", "pressure_GPa",
        "pressure_state", "source"]
fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
sc = df[df["label_state"] == "superconductor"]
print("supercondutores:", len(sc), "| com CIF:", int(sc["has_cif"].sum()))
print("por familia: n | com CIF | Tc mediana | Tc>100 | com pressao")
for fam, g in sc.groupby("family"):
    print("  %-14s n=%6d cif=%5.1f%% Tc_med=%6.2f Tc>100=%4d press=%3d" % (
        fam, len(g), 100 * g["has_cif"].mean(), g["Tc_K"].median(),
        int((g["Tc_K"] > 100).sum()), int((g["pressure_GPa"] > 0).sum())), flush=True)
org = df[df["family"] == "organic"]
print()
print("organic: n=%d superconductors=%d confirmed_non_sc=%d cif=%.1f%%" % (
    len(org), int((org["label_state"] == "superconductor").sum()),
    int((org["label_state"] == "confirmed_non_sc").sum()), 100 * org["has_cif"].mean()))
print("organic fontes:", org["source"].value_counts().to_dict())
print()
print("Tc>100 global:", int((df["Tc_K"] > 100).sum()), "| Tc>150:", int((df["Tc_K"] > 150).sum()),
      "| Tc>100 com CIF:", int(((df["Tc_K"] > 100) & df["has_cif"]).sum()))
print("pressure_state:", df["pressure_state"].value_counts().to_dict())
print("hydride com pressao:", int(((df["family"] == "hydride") & (df["pressure_GPa"] > 0)).sum()),
      "/", int((df["family"] == "hydride").sum()))
