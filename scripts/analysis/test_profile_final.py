# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "huggingface_hub", "pymatgen", "torch", "scipy"]
# ///
"""Perfil fisico como saida final: qualidade do perfil previsto nos 161.

O phys_encoder.pt foi treinado em 70.088 linhas (os 161 excluidos), entao as
previsoes nos 161 sao out-of-sample. Mede MAE, Spearman e a distribuicao
prevista vs verdadeira, e Allen-Dynes com lambda/omega_log previstos vs
verdadeiros no subconjunto de mesma fonte (remove o mismatch de proveniencia).
"""
import json
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem, hf_hub_download

sys.path.insert(0, "scripts/jobs")
from test_phys_encoder import CGC, collate, build_graphs, PHYS, ad_tc

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("profile_final")

REPO_D = "Lumazini-Code/Delta-Supercon-distilled"
REPO_E = "Lumazini-Code/delta-supercon-phys-encoder"


def main():
    from scipy.stats import spearmanr

    fs = HfFileSystem()
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + REPO_D + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=[
                "structure_cif", "label_state", "Tc_K", "lambda", "omega_log",
                "DOS_EF", "debye_T", "phonon_freq", "prop_sources"]).to_pandas())
    df = pd.concat(fr, ignore_index=True)
    sc = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].reset_index(drop=True)
    log.info("sc=%d", len(sc))

    p = hf_hub_download(REPO_E, "phys_encoder.pt", repo_type="dataset")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model = CGC(n_tasks=len(PHYS))
    model.load_state_dict(ck["state"])
    model.eval()
    pj = hf_hub_download(REPO_E, "phys_encoder.json", repo_type="dataset")
    meta = json.load(open(pj))
    mu = np.array(meta["mu"]); sd = np.array(meta["sd"])

    gs = build_graphs(sc["structure_cif"].tolist(), workers=8)
    pv = []
    with torch.no_grad():
        for i in range(0, len(gs), 32):
            b = list(range(i, min(i + 32, len(gs))))
            z, s, d, dd, bb, deg, dgs = collate(gs, b, "cpu")
            out = model(z, s, d, dd, bb, deg, dgs)[0][:, :, 0].numpy()
            pv.append(out)
    pv = np.concatenate(pv) * sd + mu

    for j, name in enumerate(PHYS):
        true = sc[name].to_numpy(dtype=np.float64)
        pred = pv[:, j]
        ok = np.isfinite(true) & np.isfinite(pred)
        mae = float(np.abs(pred[ok] - true[ok]).mean())
        base = float(np.abs(true[ok] - true[ok].mean()).mean())
        rho = float(spearmanr(pred[ok], true[ok]).statistic)
        log.info("%-12s MAE=%.4f base=%.4f (%.0f%%) spearman=%.3f | pred med=%.3f true med=%.3f",
                 name, mae, base, 100 * mae / max(base, 1e-9), rho,
                 float(np.median(pred[ok])), float(np.median(true[ok])))

    lam_t = sc["lambda"].to_numpy(dtype=np.float64)
    wl_t = sc["omega_log"].to_numpy(dtype=np.float64)
    lam_p = pv[:, 0]; wl_p = pv[:, 1]
    lt = np.log(sc["Tc_K"].to_numpy(dtype=np.float64))

    same = []
    for s_ in sc["prop_sources"].astype(str):
        d_ = {}
        for tok in s_.split(";"):
            if ":" in tok:
                k, v = tok.split(":", 1)
                d_[k] = v
        same.append(d_.get("lambda") == d_.get("omega_log") and "lambda" in d_)
    same = np.array(same)
    log.info("mesma fonte: %d de %d", int(same.sum()), len(same))

    for label, lam, wl in (("previsto", lam_p, wl_p), ("verdadeiro", lam_t, wl_t)):
        for sub, mask in (("todos", np.ones(len(sc), bool)), ("mesma fonte", same)):
            if mask.sum() == 0:
                continue
            pred_tc = ad_tc(lam[mask], wl[mask])
            ok = np.isfinite(pred_tc) & (pred_tc > 0)
            if ok.sum() == 0:
                continue
            base_sub = float(np.abs(lt[mask] - lt[mask].mean()).mean())
            mae = float(np.abs(np.log(pred_tc[ok]) - lt[mask][ok]).mean())
            corr = float(np.corrcoef(np.log(pred_tc[ok]), lt[mask][ok])[0, 1])
            log.info("AD %-10s %-12s MAE=%.4f base=%.4f corr=%.3f n=%d",
                     label, sub, mae, base_sub, corr, int(ok.sum()))


if __name__ == "__main__":
    main()
