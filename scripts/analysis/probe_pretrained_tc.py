# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "pandas", "pyarrow", "pymatgen",
#                "scikit-learn", "huggingface_hub"]
# ///
"""Sonda linear nas representacoes congeladas do CGCNN pre-treinado.

Antes de gastar GPU no fine-tune: as 128 dims do pooling (fc1) do modelo
pre-treinado carregam sinal de log(Tc)? Ridge 5-fold nos 161 supercondutores,
contra o baseline de prever a media. Se a sonda nao bate o baseline, a cabeca
de Tc nao tem o que aprender com as torres congeladas e o fine-tune precisa
descongelar (--unfreeze).
"""
import logging
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem, hf_hub_download

sys.path.insert(0, "scripts/jobs")
from finetune_tc import CGC, collate, graphs_of, REPO_D, REPO_PRE

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("probe")


def main():
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fs = HfFileSystem()
    fr = []
    for sp in ("train", "val", "test"):
        with fs.open("datasets/" + REPO_D + "/data/" + sp + ".parquet", "rb") as fh:
            fr.append(pq.read_table(fh, columns=[
                "structure_cif", "label_state", "Tc_K"]).to_pandas())
    df = pd.concat(fr, ignore_index=True)
    sc = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].reset_index(drop=True)
    y = np.log(sc["Tc_K"].to_numpy(dtype=np.float64))
    log.info("sc=%d sd_log_tc=%.3f", len(y), y.std())

    p = hf_hub_download(REPO_PRE, "pretrain_cgcnn_scale.pt", repo_type="dataset")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model = CGC()
    model.load_state_dict(ck["state"], strict=False)
    model.eval()

    gs = graphs_of(sc["structure_cif"].tolist())
    feats = []
    with torch.no_grad():
        for i in range(0, len(gs), 32):
            b = list(range(i, min(i + 32, len(gs))))
            z, s, d, dd, bb, deg, dgs = collate(gs, b, "cpu")
            h = model.reps(z, s, d, dd, bb, deg, dgs)
            feats.append(h.numpy())
    X = np.concatenate(feats)
    log.info("features=%s", X.shape)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        errs, bases = [], []
        for tr, te in kf.split(X):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            m.fit(X[tr], y[tr])
            pred = m.predict(X[te])
            errs.append(np.abs(pred - y[te]).mean())
            bases.append(np.abs(y[te] - y[tr].mean()).mean())
        log.info("ridge alpha=%g MAE=%.4f base=%.4f", alpha,
                 float(np.mean(errs)), float(np.mean(bases)))
    # correlacao de cada dim com log(Tc)
    corr = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    corr = np.nan_to_num(corr)
    top = np.argsort(-np.abs(corr))[:5]
    log.info("top correlacoes: %s", [(int(j), round(float(corr[j]), 3)) for j in top])


if __name__ == "__main__":
    main()
