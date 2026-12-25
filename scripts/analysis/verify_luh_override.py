# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Verifica LuH e tc_flags no canonical depois do override."""
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["formula_reduced", "Tc_K", "tc_flags", "lambda", "omega_log", "label_state", "source"]
fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
hits, n_flags = [], 0
for f in files:
    with fs.open(f, "rb") as fh:
        t = pq.read_table(fh, columns=COLS).to_pandas()
    m = t[t["formula_reduced"].astype(str) == "LuH"]
    if len(m):
        hits.append(m)
    n_flags += int((t["tc_flags"].astype(str) == "tc_override_manual").sum())
df = pd.concat(hits, ignore_index=True)
print("LuH:", df.to_dict("records"))
print("tc_override_manual global:", n_flags)
