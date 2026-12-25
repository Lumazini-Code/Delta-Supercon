# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Allen-Dynes no dominio fisico (lambda > 0.3) e correlacao separada com
lambda e omega_log — o que carrega sinal."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["Tc_K", "label_state", "lambda", "omega_log", "prop_sources",
        "family", "formula_reduced"]


def parse_src(s, prop):
    for tok in str(s).split(";"):
        if tok.startswith(prop + ":"):
            return int(tok.split(":")[1])
    return -1


def ad(lam, wlog, mu=0.1):
    den = lam - mu * (1 + 0.62 * lam)
    out = np.full(len(lam), np.nan)
    ok = np.isfinite(lam) & np.isfinite(wlog) & (den > 0)
    out[ok] = (wlog[ok] / 1.2) * np.exp(-1.04 * (1 + lam[ok]) / den[ok])
    return out


fs = HfFileSystem()
files = sorted(f for f in fs.glob("datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
parts = []
for f in files:
    with fs.open(f, "rb") as fh:
        parts.append(pq.read_table(fh, columns=COLS).to_pandas())
df = pd.concat(parts, ignore_index=True)
d = df[df["lambda"].notna() & df["omega_log"].notna()].copy()
d = d[pd.to_numeric(d["Tc_K"], errors="coerce") > 0]
d["lam_p"] = d["prop_sources"].map(lambda s: parse_src(s, "lambda"))
d["wlog_p"] = d["prop_sources"].map(lambda s: parse_src(s, "omega_log"))
same = d[(d["lam_p"] == 20) & (d["wlog_p"] == 20)].copy()

lam = same["lambda"].to_numpy(float)
wl = same["omega_log"].to_numpy(float)
tc = same["Tc_K"].to_numpy(float)
lt = np.log(tc)

print("== same scquest: n=%d" % len(same))
print("lambda quantis:", np.round(np.quantile(lam, [.05, .25, .5, .75, .95]), 2))
for lo in (0.0, 0.2, 0.3, 0.4, 0.5):
    m = lam > lo
    if m.sum() < 10:
        continue
    p = ad(lam[m], wl[m])
    o = np.isfinite(p) & (p > 0)
    e = np.abs(np.log(p[o]) - lt[m][o])
    base = np.abs(lt[m] - lt[m].mean()).mean()
    r = np.corrcoef(np.log(p[o]), lt[m][o])[0, 1] if o.sum() > 2 else np.nan
    print("lambda>%.1f: n=%3d  MAE=%.3f  base=%.3f  corr=%+.3f  med_err=%.3f" % (
        lo, int(m.sum()), e.mean(), base, r, np.median(np.abs(np.log(p[o]) - lt[m][o]))))

m = lam > 0.3
print()
print("== lambda>0.3: correlacao separada (n=%d)" % m.sum())
print("  corr log(lambda) vs log(Tc): %+.3f" % np.corrcoef(np.log(lam[m]), lt[m])[0, 1])
print("  corr log(wlog)   vs log(Tc): %+.3f" % np.corrcoef(np.log(wl[m]), lt[m])[0, 1])
print("  corr log(lam*wlog) vs log(Tc): %+.3f" % np.corrcoef(np.log(lam[m] * wl[m]), lt[m])[0, 1])

# o que sao as linhas com lambda < 0.3?
low = same[lam <= 0.3]
print()
print("== lambda<=0.3: n=%d  Tc_med=%.2f" % (len(low), low["Tc_K"].median()))
print("  familia:", low["family"].value_counts().to_dict())
print("  exemplos:", low[["formula_reduced", "Tc_K", "lambda", "omega_log"]].head(8).to_dict("records"))
print("  Tc>1 com lambda<=0.3: %d" % int((low["Tc_K"] > 1).sum()))

# hidretos do same-source
h = same[same["family"] == "hydride"]
print()
print("== hidretos same-source n=%d" % len(h))
for _, r in h.iterrows():
    p = ad(np.array([r["lambda"]]), np.array([r["omega_log"]]))[0]
    print("  %-12s Tc=%7.2f lam=%5.2f wlog=%6.1f pred=%7.1f" % (
        r["formula_reduced"], r["Tc_K"], r["lambda"], r["omega_log"], p))
