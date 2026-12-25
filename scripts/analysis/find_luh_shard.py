# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Acha o shard/row group que contem LuH e mostra a linha com indice e schema."""
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
for f in files:
    with fs.open(f, "rb") as fh:
        pf = pq.ParquetFile(fh)
        names = pf.schema_arrow.names
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["formula_reduced", "Tc_K"]).to_pandas()
            m = t[t["formula_reduced"].astype(str) == "LuH"]
            if len(m):
                print("SHARD", f, "row_group", rg, "idx", list(m.index),
                      "Tc_K", list(m["Tc_K"]))
                print("cols", len(names))
                print("rg rows", pf.metadata.row_group(rg).num_rows)
                print("file rows", pf.metadata.num_rows, "row_groups", pf.num_row_groups)
                # schema da coluna
                print("Tc_K tipo:", pf.schema_arrow.field("Tc_K").type)
