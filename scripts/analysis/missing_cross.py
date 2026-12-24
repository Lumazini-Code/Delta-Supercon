# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Imprime o cruzamento ausencia x familia e x fonte (compacto)."""
import json
from huggingface_hub import HfFileSystem
import pandas as pd
import pyarrow.parquet as pq

COLS = ["family", "label_state", "source", "lambda", "omega_log", "DOS_EF",
        "debye_T", "phonon_freq", "e_above_hull", "band_gap", "formation_energy",
        "magmom", "eps_static", "bulk_modulus", "shear_modulus", "pressure_GPa"]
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
print("linhas", len(df), flush=True)

def pct(s):
    return round(float(s) * 100, 3)

print("== por familia: % de preenchimento (n | lam | wlog | DOS | hull | gap | magmom)")
for fam, g in df.groupby("family"):
    print("%-14s n=%8d  lam=%6.2f wlog=%6.2f DOS=%6.2f hull=%6.1f gap=%6.1f magmom=%6.1f" % (
        fam, len(g), pct(g["lambda"].notna().mean()),
        pct(g["omega_log"].notna().mean()), pct(g["DOS_EF"].notna().mean()),
        pct(g["e_above_hull"].notna().mean()), pct(g["band_gap"].notna().mean()),
        pct(g["magmom"].notna().mean())), flush=True)

print()
print("== por fonte: n | lam% | wlog% | DOS% | debye% | hasTc%")
for src, g in df.groupby("source"):
    print("%-22s n=%8d lam=%5.1f wlog=%5.1f DOS=%5.1f debye=%5.1f" % (
        src, len(g), pct(g["lambda"].notna().mean()), pct(g["omega_log"].notna().mean()),
        pct(g["DOS_EF"].notna().mean()), pct(g["debye_T"].notna().mean())), flush=True)

# linhas sem nenhuma propriedade
n_props = df[PROPS].notna().sum(axis=1)
zero = df[n_props == 0]
print()
print("linhas sem NENHUMA prop:", len(zero))
print("  por fonte:", zero["source"].value_counts().to_dict())
print("  por familia:", zero["family"].value_counts().to_dict())
print("  por label:", zero["label_state"].value_counts().to_dict())
print("  com Tc?", zero["label_state"].eq("superconductor").sum())

# linhas sem estrutura? (has_cif nao lido; usar spacegroup nao lido) -> pular
