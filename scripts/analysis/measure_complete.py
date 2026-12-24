# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Mede o regime completo: linhas com as 12 propriedades numericas preenchidas
(+ has_cif/spacegroup) e mostra quantos row groups cada shard teria de ler."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

NUM = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
       "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
       "bulk_modulus", "shear_modulus"]
COLS = NUM + ["formula_reduced", "has_cif", "spacegroup", "label_state",
              "family", "split", "Tc_K", "source"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
print("linhas", len(df), flush=True)

full12 = df[NUM].notna().all(axis=1)
print("todas as 12 numericas:", int(full12.sum()), flush=True)
full12cif = full12 & df["has_cif"].astype(bool)
print("  + has_cif:", int(full12cif.sum()), flush=True)
sg = df["spacegroup"].astype(str).str.len() > 0
print("  + spacegroup nao vazio:", int((full12cif & sg).sum()), flush=True)

sub = df[full12cif & sg]
print("por familia:", sub["family"].value_counts().to_dict())
print("por label:", sub["label_state"].value_counts().to_dict())
print("por split:", sub["split"].value_counts().to_dict())
print("por fonte:", sub["source"].value_counts().head(10).to_dict())
print("Tc notna:", int(sub["Tc_K"].notna().sum()), "mediana:", float(sub["Tc_K"].median()))
print("formulas unicas:", sub["formula_reduced"].nunique())

# quantos row groups o filtro toca? (estimativa: 20k linhas por row group)
print()
print("row groups por shard (metadata):")
import pyarrow.parquet as pq2
tot_rg = 0
for f in files[:3]:
    with fs.open(f, "rb") as fh:
        pf = pq2.ParquetFile(fh)
        print(" ", f.split("/")[-2] + "/" + f.split("/")[-1], "rg=", pf.num_row_groups, "rows=", pf.metadata.num_rows)
        tot_rg += pf.num_row_groups
