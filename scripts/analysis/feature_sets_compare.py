# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub", "scikit-learn", "numpy", "pymatgen"]
# ///
"""Compara conjuntos de features no MESMO split (5-fold CV sobre os 161 sc do
Delta-Supercon-distilled): 12 propriedades numericas vs composicao (fracoes
elementares) vs estrutura (descritores simples do CIF). Alvo log(Tc), MAE."""
import json
import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("featsets")

RID = "Lumazini-Code/Delta-Supercon-distilled"
PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
         "e_above_hull", "band_gap", "formation_energy", "magmom",
         "eps_static", "bulk_modulus", "shear_modulus"]
COLS = PROPS + ["Tc_K", "label_state", "formula_reduced", "structure_cif"]


def main():
    from pymatgen.core import Composition
    from pymatgen.io.cif import CifParser
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold

    t0 = time.monotonic()
    fs = HfFileSystem()
    frames = []
    for split in ("train", "val", "test"):
        with fs.open("datasets/" + RID + "/data/" + split + ".parquet", "rb") as fh:
            frames.append(pq.read_table(fh, columns=COLS).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    d = df[(df["label_state"] == "superconductor") & (df["Tc_K"] > 0)].copy()
    log.info("sc=%d", len(d))

    # 1) composicao: fracoes elementares
    from pymatgen.core import Element
    elems = [e.symbol for e in Element]
    comp_mat = np.zeros((len(d), len(elems)), dtype=np.float64)
    for i, f in enumerate(d["formula_reduced"]):
        try:
            c = Composition(f)
            for k, v in c.fractional_composition.get_el_amt_dict().items():
                if k in elems:
                    comp_mat[i, elems.index(k)] = v
        except Exception:
            pass

    # 2) estrutura: descritores simples do CIF
    struct_rows = []
    for i, cif in enumerate(d["structure_cif"]):
        try:
            s = CifParser.from_str(cif).parse_structures(primitive=False)[0]
            dm = s.distance_matrix
            np.fill_diagonal(dm, np.inf)
            nn = dm.min(axis=1)
            nn = nn[np.isfinite(nn)]
            if nn.size == 0:
                nn = np.array([0.0])
            sg = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number()
            struct_rows.append([s.num_sites, s.volume / s.num_sites,
                                float(s.density), float(sg),
                                float(nn.min()), float(nn.mean())])
        except Exception as e:
            struct_rows.append([np.nan] * 6)
    struct_mat = np.array(struct_rows, dtype=np.float64)
    struct_mat[~np.isfinite(struct_mat)] = np.nan
    log.info("estrutura ok=%d/%d", int(np.isfinite(struct_mat[:, 0]).sum()), len(d))

    props_mat = d[PROPS].to_numpy(dtype=np.float64)
    y = np.log(d["Tc_K"].to_numpy(dtype=np.float64))
    names = {"props": props_mat, "comp": comp_mat, "struct": struct_mat}

    def rf():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                     max_depth=8, random_state=0, n_jobs=-1)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    out = {"n_sc": int(len(d)), "sets": {}}
    sets = [
        ("props", ["props"]),
        ("comp", ["comp"]),
        ("struct", ["struct"]),
        ("props+comp", ["props", "comp"]),
        ("props+struct", ["props", "struct"]),
        ("props+comp+struct", ["props", "comp", "struct"]),
    ]
    base_errs = []
    for tr, te in kf.split(y):
        base_errs.append(float(np.abs(y[tr].mean() - y[te]).mean()))
    out["baseline_mae"] = float(np.mean(base_errs))
    out["baseline_std"] = float(np.std(base_errs))
    log.info("baseline (media) cv_mae=%.3f +- %.3f", out["baseline_mae"], out["baseline_std"])

    for label, keys in sets:
        X = np.hstack([names[k] for k in keys])
        errs = []
        for tr, te in kf.split(y):
            # imputa NaN de descritor (se houver) com a media do treino
            Xt, Xe = X[tr].copy(), X[te].copy()
            mu = np.nanmean(Xt, axis=0)
            inds = np.where(np.isnan(Xt))
            Xt[inds] = np.take(mu, inds[1])
            inds = np.where(np.isnan(Xe))
            Xe[inds] = np.take(mu, inds[1])
            m = rf().fit(Xt, y[tr])
            errs.append(float(np.abs(m.predict(Xe) - y[te]).mean()))
        out["sets"][label] = {"dim": int(X.shape[1]),
                              "cv_mae": float(np.mean(errs)),
                              "cv_std": float(np.std(errs))}
        log.info("%-18s dim=%3d cv_mae=%.3f +- %.3f (baseline %.3f)",
                 label, X.shape[1], out["sets"][label]["cv_mae"],
                 out["sets"][label]["cv_std"], out["baseline_mae"])

    out["elapsed_s"] = time.monotonic() - t0
    with open("/tmp/feature_sets_compare.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
