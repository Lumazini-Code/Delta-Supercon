# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Fecha a analise: das linhas sem propriedade nenhuma, quantas tem CIF e
quantas tem Tc; e a distribuicao de pressure_state / tc_flags."""
import json
from huggingface_hub import HfFileSystem
import pandas as pd
import pyarrow.parquet as pq

COLS = ["family", "label_state", "source", "has_cif", "Tc_K", "Tc_std",
        "Tc_censoring_L", "pressure_state", "quality_tier", "tc_flags",
        "n_measurements", "missingness_mask",
        "lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
        "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
        "bulk_modulus", "shear_modulus"]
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

df["n_props"] = df[PROPS].notna().sum(axis=1)
zero = df[df["n_props"] == 0]
print()
print("== linhas sem nenhuma prop:", len(zero), "(%.1f%%)" % (100 * len(zero) / len(df)))
print("   has_cif:", round(100 * zero["has_cif"].mean(), 1), "%")
print("   has_cif por fonte:", {k: round(100 * v, 1) for k, v in zero.groupby("source")["has_cif"].mean().items()})
print("   supercondutores:", int((zero["label_state"] == "superconductor").sum()),
      "| com Tc:", int(zero["Tc_K"].notna().sum()),
      "| Tc mediano:", float(zero["Tc_K"].median()) if zero["Tc_K"].notna().any() else None)
print("   confirmed_non_sc:", int((zero["label_state"] == "confirmed_non_sc").sum()))

print()
print("== TODAS: has_cif por label_state")
for k, g in df.groupby("label_state"):
    print("  %-18s n=%8d cif=%5.1f%% Tc=%5.1f%%" % (k, len(g), 100 * g["has_cif"].mean(), 100 * g["Tc_K"].notna().mean()))

print()
print("== pressure_state:", df["pressure_state"].value_counts().to_dict())
print("== tc_flags:", df["tc_flags"].value_counts().head(8).to_dict())
print("== quality_tier:", df["quality_tier"].value_counts().to_dict())
print("== n_measurements>1:", int((df["n_measurements"] > 1).sum()))
print("== Tc_censoring_L notna:", int(df["Tc_censoring_L"].notna().sum()),
      "| mediana L:", float(df["Tc_censoring_L"].median()))

# supercondutores: quantos tem CIF e alguma prop
sc = df[df["label_state"] == "superconductor"]
print()
print("== supercondutores:", len(sc))
print("   com CIF:", int(sc["has_cif"].sum()))
print("   com CIF e >=1 prop:", int((sc["has_cif"] & (sc["n_props"] > 0)).sum()))
print("   com CIF e >=3 props:", int((sc["has_cif"] & (sc["n_props"] >= 3)).sum()))
print("   sem CIF e sem prop:", int((~sc["has_cif"] & (sc["n_props"] == 0)).sum()))
print("   n_structures>1:", int((sc["n_structures"] > 1).sum()) if "n_structures" in sc else "n/a")
