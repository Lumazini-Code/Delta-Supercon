# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Cria o dataset dst_repo com as linhas do canonical que tem TODAS as
propriedades numericas preenchidas (regime completo) + CIF e spacegroup.

O canonical tem ~25,9 GB de parquet (106 GB de structure_cif descomprimido).
Filtrar lendo tudo seria caro, entao o filtro roda row group a row group: as
colunas leves decidem se ha candidato e so os row groups com candidato sao
lidos na coluna structure_cif (78% dos bytes).
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("distill")

SRC_REPO = "Lumazini-Code/delta-supercon"
NUM_PROPS = ["lambda", "omega_log", "DOS_EF", "debye_T", "phonon_freq",
             "e_above_hull", "band_gap", "formation_energy", "magmom",
             "eps_static", "bulk_modulus", "shear_modulus"]
LIGHT = NUM_PROPS + ["formula_reduced", "has_cif", "spacegroup", "label_state",
                     "family", "split", "Tc_K", "Tc_censoring_L", "source",
                     "quality_tier", "material_id", "pressure_GPa",
                     "pressure_state", "Tc_std", "n_measurements",
                     "missingness_mask", "tc_flags", "family_holdout",
                     "also_in", "prop_sources", "n_structures", "is_organic",
                     "structure_cif"]
CIF_ROW_BUDGET = 150 * 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-out", default="Lumazini-Code/Delta-Supercon-distilled")
    ap.add_argument("--src", default=SRC_REPO)
    args = ap.parse_args()

    t0 = time.monotonic()
    fs = HfFileSystem()
    files = sorted(f for f in fs.glob("datasets/" + args.src +
                                      "/canonical/**/*.parquet"))
    log.info("shards=%d", len(files))

    frames = []
    scanned = 0
    rg_read = 0
    rg_total = 0

    for i, f in enumerate(files):
        with fs.open(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in LIGHT if c in pf.schema_arrow.names]
            rg_total += pf.num_row_groups
            for rg in range(pf.num_row_groups):
                leves = pf.read_row_group(
                    rg, columns=[c for c in cols if c != "structure_cif"])
                df = leves.to_pandas()
                scanned += len(df)
                full = df[NUM_PROPS].notna().all(axis=1)
                full &= df["has_cif"].astype(bool)
                full &= df["spacegroup"].astype(str).str.len() > 0
                if not full.any():
                    continue
                rg_read += 1
                completo = pf.read_row_group(rg, columns=cols).to_pandas()
                sel = completo[full.to_numpy()]
                frames.append(sel)
                log.info("cand shard=%s rg=%d n=%d total=%d",
                         f.split("/")[-2] + "/" + f.split("/")[-1], rg,
                         len(sel), sum(len(x) for x in frames))
        if (i + 1) % 20 == 0:
            log.info("lidos %d/%d shards candidatos=%d", i + 1, len(files),
                     sum(len(x) for x in frames))

    df = pd.concat(frames, ignore_index=True)
    log.info("linhas=%d de %d lidas; row groups lidos=%d/%d", len(df), scanned,
             rg_read, rg_total)
    df = df.sort_values("formula_reduced").reset_index(drop=True)

    api = HfApi()
    out = Path("/tmp/distill")
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, g in df.groupby("split", sort=True):
        p = out / (split + ".parquet")
        mean_cif = max(1, int(g["structure_cif"].str.len().mean()))
        rg_size = max(1, CIF_ROW_BUDGET // mean_cif)
        pq.write_table(pa.Table.from_pandas(g, preserve_index=False), p,
                       compression="zstd", row_group_size=rg_size)
        counts[split] = len(g)
        api.upload_file(path_or_fileobj=str(p),
                        path_in_repo="data/" + p.name,
                        repo_id=args.repo_out, repo_type="dataset",
                        commit_message="distill: split " + split)
        log.info("upload %s linhas=%d bytes=%d rg=%d", split, len(g),
                 p.stat().st_size, rg_size)

    readme = out / "README.md"
    readme.write_text(
        "# Delta Supercon — distilled (regime completo)\n\n"
        "Subconjunto do canonical " + args.src + " com **todas as 12 "
        "propriedades numericas preenchidas** (lambda, omega_log, DOS_EF, "
        "debye_T, phonon_freq, e_above_hull, band_gap, formation_energy, "
        "magmom, eps_static, bulk_modulus, shear_modulus), alem de CIF e "
        "spacegroup.\n\n"
        "Total: **" + str(len(df)) + " linhas**.\n\n"
        "Splits: " + ", ".join(s + "=" + str(n) for s, n in counts.items())
        + "\n\n"
        "Serve para medir o que e possivel no regime 'todas as propriedades "
        "presentes' (abelacao de missingness, docs/PROJECT.md 2.1) e para "
        "dimensionar o corte caso o dataset de treino real fique pequeno.\n\n"
        "Fonte: " + args.src + " (merge 6b2d8feb, 2026-12-24).\n",
        encoding="utf-8")
    api.upload_file(path_or_fileobj=str(readme), path_in_repo="README.md",
                    repo_id=args.repo_out, repo_type="dataset",
                    commit_message="distill: card")
    log.info("concluido linhas=%d splits=%s em %.0fs", len(df), counts,
             time.monotonic() - t0)
    print("ok:", len(df), "linhas")


if __name__ == "__main__":
    main()
