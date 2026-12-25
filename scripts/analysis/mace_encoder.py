# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "numpy",
#                "pymatgen", "ase", "torch==2.5.1", "mace-torch", "scikit-learn"]
# ///
"""Encoder de estrutura congelado (MACE-MP-0) no regime completo.

5-fold CV sobre os 161 supercondutores do Delta-Supercon-distilled: MAE em
log(Tc) com descritores do MACE (invariantes, pooling por media), sozinho e
somado as 12 propriedades numericas, contra o baseline da media.

Roda em HF Job (a maquina local nao tem GPU e o Kaggle bloqueou o DNS do
kernel). Baixa o dataset do Hub, extrai descritores, salva o resultado no
repo delta-supercon em analysis/.
"""
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, HfApi

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("mace_encoder")

RID = "Lumazini-Code/Delta-Supercon-distilled"
OUT_REPO = "Lumazini-Code/delta-supercon"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]


def load_rows():
    fs = HfFileSystem()
    rows = []
    for split in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + split + ".parquet",
                     "rb") as fh:
            df = pq.read_table(fh, columns=["formula_reduced", "Tc_K",
                                            "label_state", "structure_cif"]
                                        + PROPS).to_pandas()
        for _, r in df.iterrows():
            if r["label_state"] != "superconductor":
                continue
            if not (r["Tc_K"] == r["Tc_K"]) or r["Tc_K"] <= 0:
                continue
            rows.append({"f": r["formula_reduced"], "tc": float(r["Tc_K"]),
                         "split": split, "cif": r["structure_cif"],
                         "props": [float(r[p]) for p in PROPS]})
    log.info("supercondutores=%d", len(rows))
    return rows


def main():
    t0 = time.monotonic()
    rows = load_rows()

    from pymatgen.io.cif import CifParser
    from pymatgen.io.ase import AseAtomsAdaptor

    structs = []
    for r in rows:
        try:
            structs.append(CifParser.from_str(r["cif"])
                           .parse_structures(primitive=False)[0])
        except Exception as e:
            structs.append(None)
            log.warning("cif falhou %s: %s", r["f"], str(e)[:100])
    log.info("estruturas ok=%d/%d", sum(s is not None for s in structs), len(rows))

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("device=%s torch=%s %s", dev, torch.__version__,
             torch.cuda.get_device_name(0) if dev == "cuda" else "")

    from mace.calculators import mace_mp
    calc = mace_mp(model="small", device=dev, default_dtype="float32")
    log.info("modelo carregado")

    feats = []
    t1 = time.monotonic()
    for i, s in enumerate(structs):
        if s is None:
            feats.append(None)
            continue
        try:
            atoms = AseAtomsAdaptor.get_atoms(s)
            d = np.asarray(calc.get_descriptors(atoms, invariants_only=True),
                           dtype=np.float32)
            feats.append(d.mean(axis=0) if d.ndim == 2 else None)
        except Exception as e:
            log.warning("descritor falhou %s: %s", rows[i]["f"], str(e)[:120])
            feats.append(None)
        if (i + 1) % 20 == 0:
            log.info("descritores %d/%d (%.0fs)", i + 1, len(rows),
                     time.monotonic() - t1)

    valid = [i for i, f in enumerate(feats) if f is not None]
    log.info("descritores validos=%d em %.0fs", len(valid), time.monotonic() - t1)
    X_desc = np.stack([feats[i] for i in valid])
    y = np.log(np.array([rows[i]["tc"] for i in valid], dtype=np.float64))
    Xp = np.array([rows[i]["props"] for i in valid], dtype=np.float64)

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    out = {"n_sc": int(len(y)), "desc_dim": int(X_desc.shape[1]),
           "device": dev, "torch": torch.__version__}

    def cv(X, model_name):
        errs, base = [], []
        for tr, te in kf.split(y):
            if model_name == "ridge":
                m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            else:
                m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                          max_depth=8, random_state=0, n_jobs=-1)
            m.fit(X[tr], y[tr])
            errs.append(float(np.abs(m.predict(X[te]) - y[te]).mean()))
            base.append(float(np.abs(y[tr].mean() - y[te]).mean()))
        return float(np.mean(errs)), float(np.std(errs)), float(np.mean(base))

    for label, X in (("desc", X_desc), ("props", Xp),
                     ("desc+props", np.hstack([X_desc, Xp]))):
        for name in ("ridge", "rf"):
            e, sd, b = cv(X, name)
            out[label + "_" + name] = {"mae": e, "std": sd, "baseline": b}
            log.info("%-11s %-5s dim=%4d MAE=%.3f +- %.3f (baseline %.3f)",
                     label, name, X.shape[1], e, sd, b)

    out["elapsed_s"] = time.monotonic() - t0
    with open("/tmp/mace_result.json", "w") as fh:
        json.dump(out, fh, indent=1)
    np.save("/tmp/mace_desc.npy", X_desc)

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.upload_file(path_or_fileobj="/tmp/mace_result.json",
                    path_in_repo="analysis/mace_encoder_result.json",
                    repo_id=OUT_REPO, repo_type="dataset",
                    commit_message="mace_mp small: descritores no regime completo")
    api.upload_file(path_or_fileobj="/tmp/mace_desc.npy",
                    path_in_repo="analysis/mace_desc.npy",
                    repo_id=OUT_REPO, repo_type="dataset",
                    commit_message="mace_mp small: matriz de descritores")
    log.info("resultado salvo no Hub; concluido em %.0fs", time.monotonic() - t0)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
