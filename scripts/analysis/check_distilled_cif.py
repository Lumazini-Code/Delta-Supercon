# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Tamanho dos CIFs do Delta-Supercon-distilled e cobertura dos 161 sc."""
import io
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

RID = "Lumazini-Code/Delta-Supercon-distilled"
fs = HfFileSystem()
tot = []
for split in ("train", "val", "test"):
    with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
        df = pq.read_table(fh, columns=["formula_reduced", "Tc_K", "label_state",
                                        "structure_cif"]).to_pandas()
    tot.append(df)
df = pd.concat(tot, ignore_index=True)
sc = df[df["label_state"] == "superconductor"]
ln = df["structure_cif"].str.len()
print("linhas=%d  cif len: min=%d med=%d max=%d total=%.1f MB" % (
    len(df), ln.min(), ln.median(), ln.max(), ln.sum() / 1e6))
print("sc=%d  sc com cif>0: %d" % (len(sc), int((sc["structure_cif"].str.len() > 0).sum())))
print("sc cif len med=%d" % sc["structure_cif"].str.len().median())
print("exemplo cif (primeiros 300 chars):")
print(df["structure_cif"].iloc[0][:300])
