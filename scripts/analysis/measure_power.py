# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Por faixa de n_props: quantos valores de cada propriedade-chave existem,
splits, e a dispersao de log(Tc) nos supercondutores do regime completo."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

NUM = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
       "e_above_hull", "band_gap", "formation_energy", "magmom", "eps_static",
       "bulk_modulus", "shear_modulus"]
KEY = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq", "bulk_modulus"]
COLS = NUM + ["label_state", "family", "split", "Tc_K", "source", "has_cif"]

fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
df["n_props"] = df[NUM].notna().sum(axis=1)

print("== por faixa: linhas | sc | sc_teste | lambda | wlog | DOS | debye | bulk")
for k in (12, 11, 10, 9, 8):
    g = df[df["n_props"] == k]
    sc = g[g["label_state"] == "superconductor"]
    print("n=%2d linhas=%6d sc=%4d sc_test=%3d lam=%5d wlog=%5d DOS=%5d debye=%5d bulk=%5d" % (
        k, len(g), len(sc), int((sc["split"] == "test").sum()),
        int(g["lambda"].notna().sum()), int(g["omega_log"].notna().sum()),
        int(g["DOS_EF"].notna().sum()), int(g["debye_T"].notna().sum()),
        int(g["bulk_modulus"].notna().sum())), flush=True)

cum = df[df["n_props"] >= 9]
print()
print("== cumulativo n_props>=9: linhas=%d sc=%d lam=%d" % (
    len(cum), int((cum["label_state"] == "superconductor").sum()),
    int(cum["lambda"].notna().sum())))
print("   splits:", cum["split"].value_counts().to_dict())
print("   sc por split:", cum[cum["label_state"] == "superconductor"]["split"].value_counts().to_dict())

full = df[df["n_props"] == 12]
sc = full[full["label_state"] == "superconductor"]
lt = np.log(pd.to_numeric(sc["Tc_K"], errors="coerce").dropna())
print()
print("== log(Tc) do regime completo: n=%d mean=%.3f sd=%.3f" % (len(lt), lt.mean(), lt.std()))
print("   Tc: min=%.3f med=%.3f max=%.3f" % (sc["Tc_K"].min(), sc["Tc_K"].median(), sc["Tc_K"].max()))
test_lt = np.log(pd.to_numeric(sc[sc["split"] == "test"]["Tc_K"], errors="coerce").dropna())
print("   log(Tc) teste: n=%d sd=%.3f" % (len(test_lt), test_lt.std()))

# largura do IC 95% de uma media (bootstrap) para n=18 com esse sd
rng = np.random.default_rng(42)
def ci_width(n, sd, reps=2000):
    x = rng.normal(0, sd, size=(reps, n))
    means = x.mean(axis=1)
    return float(np.percentile(means, 97.5) - np.percentile(means, 2.5))
print()
print("== largura do IC95 de MAPE(log Tc) por n (sd=%.3f):" % lt.std())
for n in (18, 40, 60, 100, 161, 300, 600):
    print("   n=%4d  +- %.3f (relativo +-%.0f%%)" % (n, ci_width(n, lt.std()) / 2, 100 * (ci_width(n, lt.std()) / 2) / lt.std()))
