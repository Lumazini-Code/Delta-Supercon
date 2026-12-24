# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Mede a ausencia de propriedades no canonical por familia, label_state e
fonte. Le so as colunas leves (sem structure_cif, que e 78% dos bytes)."""
import json
from huggingface_hub import HfFileSystem
import pandas as pd
import pyarrow.parquet as pq

COLS = ["formula_reduced", "family", "label_state", "source", "split",
        "quality_tier", "pressure_GPa", "pressure_state", "Tc_K", "Tc_censoring_L",
        "lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
        "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
        "bulk_modulus", "shear_modulus", "missingness_mask"]

PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
         "bulk_modulus", "shear_modulus"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
print("shards", len(files), flush=True)

parts = []
for i, f in enumerate(files):
    with fs.open(f, "rb") as fh:
        t = pq.read_table(fh, columns=COLS)
    parts.append(t.to_pandas())
    if (i + 1) % 20 == 0:
        print("lidos", i + 1, flush=True)

df = pd.concat(parts, ignore_index=True)
print("linhas", len(df), flush=True)

out = {"rows": len(df), "n_shards": len(files)}

def frac(d, col):
    return float(d[col].notna().mean()) if col in d.columns else None

out["global"] = {c: frac(df, c) for c in PROPS}
out["global"]["pressure_GPa"] = frac(df, "pressure_GPa")
out["by_label"] = {
    str(k): {c: frac(g, c) for c in PROPS}
    for k, g in df.groupby("label_state")
}
out["by_label_n"] = {str(k): int(len(g)) for k, g in df.groupby("label_state")}
out["by_family"] = {
    str(k): {c: frac(g, c) for c in PROPS}
    for k, g in df.groupby("family")
}
out["by_family_n"] = {str(k): int(len(g)) for k, g in df.groupby("family")}

# quantas props preenchidas por linha (missingness_mask = bitmask)
df["n_props"] = df[PROPS].notna().sum(axis=1)
out["n_props_hist"] = {str(k): int(v) for k, v in df["n_props"].value_counts().sort_index().items()}
out["rows_with_any_prop"] = int((df["n_props"] > 0).sum())
out["rows_with_3plus"] = int((df["n_props"] >= 3).sum())
out["rows_with_6plus"] = int((df["n_props"] >= 6).sum())

# supercondutores com algum lambda/wlog/DOS
sc = df[df["label_state"] == "superconductor"]
out["sc_rows"] = int(len(sc))
out["sc_with_lambda"] = int(sc["lambda"].notna().sum())
out["sc_with_omega"] = int(sc["omega_log"].notna().sum())
out["sc_with_dos"] = int(sc["DOS_EF"].notna().sum())
out["sc_with_any_three"] = int((sc[["lambda", "omega_log", "DOS_EF"]].notna().any(axis=1)).sum())

# fontes: quantas linhas cada e preenchimento de lambda
out["by_source"] = {}
for s, g in df.groupby("source"):
    out["by_source"][str(s)] = {
        "n": int(len(g)),
        "lambda": float(g["lambda"].notna().mean()),
        "omega_log": float(g["omega_log"].notna().mean()),
        "DOS_EF": float(g["DOS_EF"].notna().mean()),
        "debye_T": float(g["debye_T"].notna().mean()),
        "has_Tc": float(g["Tc_K"].notna().mean()),
    }

# correlacao do missingness com o rotulo: lambda presente vs rotulo
out["lambda_by_label"] = {
    str(k): float(g["lambda"].notna().mean()) for k, g in df.groupby("label_state")
}

with open("/tmp/miss.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out["global"], indent=1))
print("n_props_hist", out["n_props_hist"])
print("sc", out["sc_rows"], out["sc_with_lambda"], out["sc_with_omega"], out["sc_with_dos"], out["sc_with_any_three"])
print("lambda_by_label", out["lambda_by_label"])
print("by_label_n", out["by_label_n"])
print("by_family_n", out["by_family_n"])
