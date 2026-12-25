# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy"]
# ///
"""Diagnostico do Allen-Dynes no recorte mesma-fonte (scquest/scquest, n=239):
distribuicao do erro, outliers, e se um mu* diferente salva a formula."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["Tc_K", "label_state", "lambda", "omega_log", "prop_sources",
        "family", "formula_reduced", "source"]
PRIO = {5: "jarvis_dft", 20: "scquest", 23: "cerqueira_hydride", 9: "3dsc_mp",
        11: "foundry_superconductivity", 12: "supercon_mdr", 21: "scdb",
        10: "3dsc_icsd"}


def parse_src(s, prop):
    for tok in str(s).split(";"):
        if tok.startswith(prop + ":"):
            return int(tok.split(":")[1])
    return -1


def ad(lam, wlog, mu):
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
d["tc_p"] = d["prop_sources"].map(lambda s: parse_src(s, "Tc_K"))
g = d[(d["lam_p"] == 20) & (d["wlog_p"] == 20)].copy()
print("same scquest n=", len(g))

lam = g["lambda"].to_numpy(float)
wl = g["omega_log"].to_numpy(float)
tc = g["Tc_K"].to_numpy(float)
lt = np.log(tc)
pred = ad(lam, wl, 0.1)
ok = np.isfinite(pred) & (pred > 0)
print("pred ok=", int(ok.sum()))
err = np.log(pred[ok]) - lt[ok]
print("erro log: mean=%.3f mediana=%.3f sd=%.3f" % (err.mean(), np.median(err), err.std()))
print("|erro| quantis:", np.round(np.quantile(np.abs(err), [.5, .75, .9, .95, .99]), 2))
print("|erro|<0.5: %d/%d" % (int((np.abs(err) < 0.5).sum()), len(err)))
print("|erro|>2: %d" % int((np.abs(err) > 2).sum()))

sub = g[ok].copy()
sub["pred"] = pred[ok]
sub["err"] = err
bad = sub.reindex(sub["err"].abs().sort_values(ascending=False).index).head(12)
print()
print("piores:")
for _, r in bad.iterrows():
    print("  %-14s Tc=%8.2f  lam=%5.2f  wlog=%7.1f  pred=%10.1f  err=%+.2f  fam=%s tcsrc=%s" % (
        r["formula_reduced"], r["Tc_K"], r["lambda"], r["omega_log"], r["pred"],
        r["err"], r["family"], PRIO.get(r["tc_p"], r["tc_p"])))

print()
print("por familia (n, mediana |erro|):")
for fam, s in sub.groupby("family"):
    print("  %-14s n=%3d  med_err=%.3f  Tc_med=%.2f" % (
        fam, len(s), np.median(np.abs(s["err"])), s["Tc_K"].median()))

print()
print("varredura de mu*:")
for mu in (0.05, 0.08, 0.10, 0.12, 0.15, 0.2):
    p = ad(lam, wl, mu)
    o = np.isfinite(p) & (p > 0)
    e = np.abs(np.log(p[o]) - lt[o])
    r = np.corrcoef(np.log(p[o]), lt[o])[0, 1]
    print("  mu*=%.2f n=%d MAE=%.3f med=%.3f corr=%+.3f" % (mu, int(o.sum()), e.mean(), np.median(e), r))

print()
print("Tc_med=%.2f  lam_med=%.2f  wlog_med=%.1f  pred_med=%.2f" % (
    np.median(tc), np.median(lam), np.median(wl), np.median(pred[ok])))
