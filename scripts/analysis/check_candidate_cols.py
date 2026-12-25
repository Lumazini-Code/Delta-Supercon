# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "scikit-learn"]
# ///
"""Checa as 5 colunas candidatas a remocao: distribuicao nos 161 sc, atalho de
missingness com 12 vs 7 bits, e o que o pretreino perde."""
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("cand")

RID = "Lumazini-Code/Delta-Supercon-distilled"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
CAND = ["band_gap", "shear_modulus", "bulk_modulus", "magmom", "eps_static"]


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fs = HfFileSystem()
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=PROPS + ["Tc_K", "label_state"]).to_pandas())
    df = pd.concat(fr, ignore_index=True)
    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].reset_index(drop=True)
    log.info("sc=%d", len(d))

    log.info("--- distribuicao nos 161 sc ---")
    for c in CAND:
        v = d[c].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            log.info("%-16s vazio", c); continue
        frac_zero = float((np.abs(v) < 1e-6).mean())
        log.info("%-16s n=%d min=%.3g med=%.3g max=%.3g frac~0=%.2f",
                 c, v.size, v.min(), np.median(v), v.max(), frac_zero)

    # atalho de missingness: 12 bits vs 7 bits (sem as 5 candidatas).
    # Usa as 1088 linhas do distilled (sc vs nao-sc) -- nos 161 so ha uma classe.
    log.info("--- atalho de missingness (AUC so com os bits de ausencia) ---")
    y = (df["label_state"] == "superconductor").astype(int).to_numpy()
    log.info("distilled=%d positivos=%d", len(df), int(y.sum()))
    for label, cols in (("12 bits", PROPS),
                        ("7 bits (sem as 5)", [c for c in PROPS if c not in CAND])):
        M = np.stack([df[c].notna().to_numpy().astype(float) for c in cols], axis=1)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for tr, te in kf.split(M):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            m.fit(M[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(M[te])[:, 1]))
        log.info("%-20s AUC=%.3f", label, float(np.mean(aucs)))

    # o que o pretreino perde
    log.info("--- pretreino DFT (4 tarefas) e fisico (5 tarefas) ---")
    for t in ["band_gap", "e_above_hull", "formation_energy", "magmom"]:
        log.info("DFT  %-16s preenchido=%d", t, int(df[t].notna().sum()))
    for t in ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq"]:
        log.info("FIS  %-16s preenchido=%d", t, int(df[t].notna().sum()))


if __name__ == "__main__":
    main()
