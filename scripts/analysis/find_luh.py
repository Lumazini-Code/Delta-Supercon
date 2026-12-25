# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Acha a linha exata LuH no canonical (formula_reduced == 'LuH')."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["formula_reduced", "Tc_K", "lambda", "omega_log", "prop_sources",
        "source", "family", "label_state", "Tc_std", "n_measurements",
        "pressure_GPa", "pressure_state"]
fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
hits = []
for f in files:
    with fs.open(f, "rb") as fh:
        t = pq.read_table(fh, columns=COLS).to_pandas()
    m = t[t["formula_reduced"].astype(str) == "LuH"]
    if len(m):
        hits.append(m)
df = pd.concat(hits, ignore_index=True)
print("Linhas LuH exato:", len(df))
for _, r in df.iterrows():
    print("formula=%s Tc=%s lam=%s wlog=%s source=%s family=%s label=%s" % (
        r["formula_reduced"], r["Tc_K"], r["lambda"], r["omega_log"],
        r["source"], r["family"], r["label_state"]))
    print("  prop_sources:", r["prop_sources"])
    print("  Tc_std=%s n_meas=%s pressure=%s (%s)" % (
        r["Tc_std"], r["n_measurements"], r["pressure_GPa"], r["pressure_state"]))
