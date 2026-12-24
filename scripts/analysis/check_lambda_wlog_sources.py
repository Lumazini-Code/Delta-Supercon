# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""De onde vem lambda e omega_log no regime completo (token prop_sources) e a
distribuicao de omega_log por origem — checa mistura de unidades K vs cm^-1."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

RID = "Lumazini-Code/Delta-Supercon-distilled"
COLS = ["Tc_K", "label_state", "lambda", "omega_log", "prop_sources", "family"]

fs = HfFileSystem()
frames = []
for split in ("train", "val", "test"):
    with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
        frames.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(frames, ignore_index=True)
d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].copy()

def src_of(s, prop):
    for tok in str(s).split(";"):
        if tok.startswith(prop + ":"):
            return tok.split(":")[1]
    return "?"

d["lam_src"] = d["prop_sources"].map(lambda s: src_of(s, "lambda"))
d["wlog_src"] = d["prop_sources"].map(lambda s: src_of(s, "omega_log"))
print("lambda por prioridade:", d["lam_src"].value_counts().to_dict())
print("omega_log por prioridade:", d["wlog_src"].value_counts().to_dict())
print("pares (lambda_src, omega_log_src):",
      d.groupby(["lam_src", "wlog_src"]).size().sort_values(ascending=False).head(8).to_dict())
print()
for src, g in d.groupby("wlog_src"):
    w = pd.to_numeric(g["omega_log"], errors="coerce")
    print("wlog_src=%s n=%d min=%.1f q25=%.1f med=%.1f q75=%.1f max=%.1f" % (
        src, len(g), w.min(), w.quantile(.25), w.median(), w.quantile(.75), w.max()))
print()
for src, g in d.groupby("lam_src"):
    v = pd.to_numeric(g["lambda"], errors="coerce")
    print("lam_src=%s n=%d min=%.2f med=%.2f max=%.2f" % (src, len(g), v.min(), v.median(), v.max()))
print()
print("familia x wlog_src:", pd.crosstab(d["family"], d["wlog_src"]).to_dict())

# Tc alto (hidretos) tem lambda?
h = d[d["family"] == "hydride"]
print("hidretos sc=%d  lambda med=%.2f  wlog med=%.1f  Tc med=%.1f" % (
    len(h), h["lambda"].median(), h["omega_log"].median(), h["Tc_K"].median()))
