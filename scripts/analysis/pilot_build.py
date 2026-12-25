# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "huggingface_hub"]
# ///
"""Extrai o piloto do pretreino multi-tarefa (50 mil estruturas com CIF e >=1
rotulo DFT) do canonical para um repo de dataset no Hub, para o kernel do
Kaggle (que nao tem internet) baixar como dataset.

Cada linha: formula_reduced, structure_cif, band_gap, e_above_hull,
formation_energy, magmom, debye_T, split.
"""
import logging
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("pilot")

TASKS = ["band_gap", "e_above_hull", "formation_energy", "magmom", "debye_T"]
COLS = TASKS + ["has_cif", "split", "formula_reduced", "structure_cif"]
N_PILOT = 50000
OUT_REPO = "Lumazini-Code/delta-supercon-pretrain-pilot"


def main():
    fs = HfFileSystem()
    # Um arquivo por split (a ordem alfabetica poe test primeiro; ler em
    # sequencia e parar cedo deixaria o piloto so com test).
    files = sorted(f for f in fs.glob(
        "datasets/Lumazini-Code/delta-supercon/canonical/**/*.parquet"))
    by_split = {}
    for f in files:
        sp = f.split("/")[-2]
        by_split.setdefault(sp, []).append(f)

    out = []
    for split, fl in sorted(by_split.items()):
        n_need = int(round(N_PILOT * len(fl) / max(len(files), 1)))
        got, rows = 0, []
        for f in fl:
            with fs.open(f, "rb") as fh:
                df = pq.read_table(fh, columns=COLS).to_pandas()
            df = df[df["has_cif"].astype(bool)]
            df = df[df[TASKS].notna().any(axis=1)]
            rows.append(df)
            got += len(df)
            if got >= n_need * 3:
                break
        g = pd.concat(rows, ignore_index=True)
        take = g.sample(n=min(n_need if n_need > 0 else N_PILOT, len(g)),
                        random_state=42)
        out.append(take)
        log.info("split=%s lidos=%d amostrados=%d", split, len(g), len(take))
    pilot = pd.concat(out, ignore_index=True)
    log.info("piloto=%d", len(pilot))
    log.info("piloto=%d splits=%s", len(pilot), pilot["split"].value_counts().to_dict())
    for t in TASKS:
        log.info("  %s notna=%d", t, int(pilot[t].notna().sum()))

    p = "/tmp/pretrain_pilot.parquet"
    pq.write_table(pa.Table.from_pandas(pilot, preserve_index=False), p,
                   compression="zstd", row_group_size=5000)
    api = HfApi()
    api.create_repo(repo_id=OUT_REPO, repo_type="dataset", exist_ok=True,
                    private=False)
    api.upload_file(path_or_fileobj=p, path_in_repo="pilot_50k.parquet",
                    repo_id=OUT_REPO, repo_type="dataset",
                    commit_message="piloto 50k: CIF + rotulos DFT")
    log.info("enviado %s", OUT_REPO)


if __name__ == "__main__":
    main()
