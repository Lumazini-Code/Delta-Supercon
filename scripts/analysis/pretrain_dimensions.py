# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Dimensiona o pretreino multi-tarefa: linhas do canonical com CIF e com cada
rotulo DFT (band_gap, e_above_hull, formation_energy, magmom, debye_T)."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom", "debye_T",
         "bulk_modulus", "shear_modulus"]
COLS = TASKS + ["has_cif", "split", "label_state", "Tc_K", "family", "source"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
print("linhas", len(df), flush=True)
print("com CIF", int(df["has_cif"].astype(bool).sum()), flush=True)

cif = df[df["has_cif"].astype(bool)]
for c in TASKS:
    print("%-18s notna total=%8d  dentro do CIF=%8d" % (
        c, int(df[c].notna().sum()), int(cif[c].notna().sum())), flush=True)

# linhas com CIF e pelo menos um rotulo DFT
cif["n_task"] = cif[TASKS[:5]].notna().sum(axis=1)
print()
print("CIF x n_tasks:", cif["n_task"].value_counts().sort_index().to_dict(), flush=True)
print("CIF com >=1 tarefa:", int((cif["n_task"] >= 1).sum()), flush=True)
print("CIF com >=2 tarefas:", int((cif["n_task"] >= 2).sum()), flush=True)
print("por split (>=1 tarefa):",
      cif[cif["n_task"] >= 1]["split"].value_counts().to_dict(), flush=True)
print("por split (todos CIF):", cif["split"].value_counts().to_dict(), flush=True)
print("fonte (>=1 tarefa):",
      cif[cif["n_task"] >= 1]["source"].value_counts().head(10).to_dict(), flush=True)
print("familia (>=1 tarefa):",
      cif[cif["n_task"] >= 1]["family"].value_counts().to_dict(), flush=True)
print("desses, supercondutores:", int((cif["n_task"] >= 1)["label_state"].eq("superconductor").sum()) if False else int((cif.loc[cif["n_task"]>=1, "label_state"]=="superconductor").sum()), flush=True)
