# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Consolida as partes do Hub no dataset canonico final.

Le parts/*/*.parquet do repo, aplica dedupe por formula, rotulo, familia,
splits e gate, e publica canonical.parquet + audit.json + sample.jsonl +
README.md. Roda no HF Jobs: nenhum byte passa pela maquina do usuario.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROPERTIES = [
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "formation_energy", "bulk_modulus", "shear_modulus", "eps_static",
    "magmom", "phonon_freq", "spacegroup", "structure_cif",
]
CANONICAL_COLUMNS = [
    "material_id", "source", "source_version", "source_hash", "formula_reduced",
    "spacegroup", "structure_cif", "family", "label_state", "Tc_K", "Tc_std",
    "n_measurements", "Tc_censoring_L", "pressure_GPa", "pressure_state",
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "missingness_mask", "quality_tier", "tc_flags", "n_structures", "split",
    "family_holdout", "also_in", "formation_energy", "bulk_modulus",
    "shear_modulus", "eps_static", "magmom", "phonon_freq", "prop_sources",
]
HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("consolidate")


def formula_elements(reduced):
    return {m.group(1) for m in _ELEM_RE.finditer(reduced)}


def consolidate(repo, holdout_family, seed):
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.monotonic()
    log.info("baixando partes de %s", repo)
    local = snapshot_download(repo, repo_type="dataset", allow_patterns="parts/*/*.parquet")
    parts = sorted(Path(local).glob("parts/*/*.parquet"))
    log.info("partes=%d", len(parts))

    frames = []
    for p in parts:
        d = pd.read_parquet(p)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    log.info("concatenado linhas=%d fontes=%s", len(df), df["source"].value_counts().to_dict())

    # dedupe por formula: mantem a linha mais completa, agrega Tc
    log.info("dedupe por formula")
    df["_score"] = (
        df["structure_cif"].astype(str).str.len().gt(0).astype(int) * 4
        + df[["band_gap", "e_above_hull", "debye_T", "formation_energy"]].notna().sum(axis=1)
    )
    df = df.sort_values("_score", ascending=False)
    agg = df.groupby("formula_reduced").agg(
        Tc_mean=("Tc_K", "mean"), Tc_std=("Tc_K", "std"),
        n_meas=("Tc_K", "count"), L_max=("Tc_censoring_L", "max"),
    )
    first = df.drop_duplicates("formula_reduced", keep="first").set_index("formula_reduced")
    first["also_in"] = df.groupby("formula_reduced")["source"].agg(
        lambda s: ",".join(sorted(set(s))))
    first["Tc_K"] = agg["Tc_mean"]
    first["Tc_std"] = agg["Tc_std"].fillna(0.0)
    first["n_measurements"] = agg["n_meas"].fillna(0).astype(int)
    first["Tc_censoring_L"] = agg["L_max"]
    df = first.reset_index()
    log.info("dedupe concluido linhas=%d", len(df))

    # rotulos
    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
    df["Tc_K"] = tc
    df["label_state"] = np.where(
        tc.notna() & (tc > 0), "superconductor",
        np.where(L.notna() & (L > 0), "confirmed_non_sc", "unidentified"))
    has_h = df["formula_reduced"].map(lambda f: "H" in formula_elements(str(f)))
    press = pd.to_numeric(df["pressure_GPa"], errors="coerce").fillna(0) > 0
    bad = (tc > 150) & ~has_h & ~press
    if bad.any():
        log.warning("Tc implausivel removido rows=%d", int(bad.sum()))
        df.loc[bad, "tc_flags"] = "tc_implausivel"
        df.loc[bad, "Tc_K"] = np.nan
        df.loc[bad, "label_state"] = "unidentified"
    log.info("rotulos %s", df["label_state"].value_counts().to_dict())

    # splits
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    df["family_holdout"] = False
    for fam, g in df.groupby("family", sort=False):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        if fam == holdout_family and n >= 20:
            df.loc[idx, "split"] = "test"
            df.loc[idx, "family_holdout"] = True
            continue
        n_test = max(1, int(round(n * 0.10))) if n >= 10 else 0
        n_val = max(1, int(round(n * 0.10))) if n >= 10 else 0
        df.loc[idx[:n_test], "split"] = "test"
        df.loc[idx[n_test:n_test + n_val], "split"] = "val"
    log.info("splits %s", df["split"].value_counts().to_dict())

    # gate
    gate = {}
    gate["formula_duplicada"] = {"value": int(df["formula_reduced"].duplicated().sum())}
    gate["formula_duplicada"]["ok"] = gate["formula_duplicada"]["value"] == 0
    multi = df.groupby("material_id")["split"].nunique()
    gate["material_em_dois_splits"] = {"value": int((multi > 1).sum()),
                                       "ok": bool((multi <= 1).all())}
    hold = set(df.loc[df["family_holdout"], "family"])
    train_f = set(df.loc[df["split"] == "train", "family"])
    gate["familia_holdout_no_treino"] = {"value": sorted(hold & train_f),
                                         "ok": not (hold & train_f)}
    leak = [c for c in df.columns if re.search(r"(?i)hc1|hc2|meissner|energy_gap|specific_heat", c)]
    gate["colunas_de_vazamento"] = {"value": leak, "ok": not leak}
    gate["tc_por_split"] = df.groupby("split")["Tc_K"].agg(
        ["count", "mean", "median", "std"]).round(3).to_dict(orient="index")
    failed = [k for k, v in gate.items() if isinstance(v, dict) and v.get("ok") is False]
    log.info("gate failed=%s", failed)

    # escrita
    out = Path("/tmp/final")
    out.mkdir(parents=True, exist_ok=True)
    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep]
    pq = out / "canonical.parquet"
    df.to_parquet(pq, index=False, compression="zstd")
    log.info("parquet linhas=%d bytes=%d", len(df), pq.stat().st_size)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "sources": df["source"].value_counts().to_dict(),
        "counts": {
            "family": df["family"].value_counts().to_dict(),
            "label_state": df["label_state"].value_counts().to_dict(),
            "split": df["split"].value_counts().to_dict(),
            "quality_tier": df["quality_tier"].value_counts().to_dict(),
        },
        "missing_rate": {p: round(float(df[p].isna().mean()), 4) for p in PROPERTIES},
        "tc_stats": {
            "count": int(df["Tc_K"].notna().sum()),
            "mean": round(float(df["Tc_K"].mean()), 3) if df["Tc_K"].notna().any() else None,
            "max": round(float(df["Tc_K"].max()), 3) if df["Tc_K"].notna().any() else None,
        },
        "gate": gate,
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=str))
    sample = df.head(200).drop(columns=["structure_cif"], errors="ignore")
    sample.to_json(out / "sample.jsonl", orient="records", lines=True, force_ascii=False)
    (out / "README.md").write_text(build_card(audit), encoding="utf-8")

    api = HfApi()
    for f in ["canonical.parquet", "audit.json", "sample.jsonl", "README.md"]:
        api.upload_file(path_or_fileobj=str(out / f), path_in_repo=f,
                        repo_id=repo, repo_type="dataset",
                        commit_message="consolidate: " + f)
        log.info("enviado %s", f)
    log.info("concluido em %.1fs", time.monotonic() - t0)
    return audit


def build_card(audit):
    L = [
        "# Delta-SuperCon - dataset canonico",
        "",
        "Gerado por scripts/job_consolidate.py em " + audit["generated_at"] + ".",
        "",
        "## Fontes",
        "",
        "| fonte | linhas |",
        "|---|---|",
    ]
    for k, v in audit["sources"].items():
        L.append("| " + k + " | " + str(v) + " |")
    L += ["", "## Contagens", "", "- linhas: " + str(audit["rows"]), ""]
    for k, v in audit["counts"].items():
        L += ["### " + k, ""]
        for kk, vv in v.items():
            L.append("- " + str(kk) + ": " + str(vv))
        L.append("")
    L += ["## Taxa de ausencia", "", "| propriedade | ausente |", "|---|---|"]
    for p, r in audit["missing_rate"].items():
        L.append("| " + p + " | " + format(r, ".1%") + " |")
    L += ["", "## Gate", "", json.dumps(audit["gate"], indent=2, ensure_ascii=False, default=str)]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Lumazini-Code/delta-supercon")
    ap.add_argument("--holdout-family", default="heavy_fermion")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    audit = consolidate(args.repo, args.holdout_family, args.seed)
    print("ok: " + str(audit["rows"]) + " linhas", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
