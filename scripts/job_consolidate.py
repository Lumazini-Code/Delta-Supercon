# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Consolida as partes do Hub no dataset canonico final, em streaming.

Duas passadas sobre as partes, sem nunca materializar o conjunto inteiro:

  passada 1  le so as colunas de decisao de cada parte e acumula, por formula,
             o score da melhor linha, os agregados de Tc e as fontes. O estado
             e limitado pelo numero de FORMULAS distintas (3,2 M), nao pelo
             numero de linhas (7,4 M).
  passada 2  rele cada parte e materializa apenas as linhas vencedoras.

Por que nao concatenar tudo: 7,4 M linhas x 1,4 KB dao ~10,4 GB, e o
pd.concat duplica para ~20,8 GB — nao cabe nos 16 GB do cpu-basic. O estado da
passada 1 fica em ~120 MB.

A passada 1 e CPU-bound (decodificar parquet + pandas), entao roda em
ProcessPoolExecutor: processos, nao threads, porque o GIL serializa o trabalho
de pandas. O numero de workers vem da cota real do cgroup, nao de
os.cpu_count(), que dentro do Job devolve os cores do host.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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

# Colunas lidas na passada 1: so o necessario para decidir a linha vencedora e
# agregar Tc. structure_cif entra apenas para saber se esta preenchida.
DECISION_COLUMNS = [
    "formula_reduced", "source", "structure_cif", "band_gap", "e_above_hull",
    "debye_T", "formation_energy", "Tc_K", "Tc_censoring_L",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("consolidate")


def cgroup_cpus():
    """Cota real de CPU do container (os.cpu_count() ve os cores do host)."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, int(q / p))
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def formula_elements(reduced):
    return {m.group(1) for m in _ELEM_RE.finditer(reduced)}


def scan_part(path):
    """Passada 1 sobre uma parte.

    Devolve (best, agg):
      best  formula -> (score, row_idx) da melhor linha da parte
      agg   formula -> [tc_sum, tc_count, tc_sq_sum, L_max, sources]
    """
    df = pd.read_parquet(path, columns=DECISION_COLUMNS)
    if df.empty:
        return {}, {}

    has_cif = df["structure_cif"].astype(str).str.len().gt(0).astype(int)
    score = (has_cif * 4
             + df[["band_gap", "e_above_hull", "debye_T", "formation_energy"]]
             .notna().sum(axis=1))

    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
    src = df["source"].astype(str)

    best = {}
    agg = {}
    for f, s, i, t, l, so in zip(df["formula_reduced"].to_numpy(),
                                 score.to_numpy(), range(len(df)),
                                 tc.to_numpy(), L.to_numpy(), src.to_numpy()):
        if not isinstance(f, str) or not f:
            continue
        cur = best.get(f)
        if cur is None or s > cur[0]:
            best[f] = (int(s), i)
        a = agg.get(f)
        if a is None:
            a = [0.0, 0, 0.0, np.nan, set()]
            agg[f] = a
        if not np.isnan(t):
            a[0] += float(t)
            a[1] += 1
            a[2] += float(t) * float(t)
        if not np.isnan(l) and (np.isnan(a[3]) or float(l) > a[3]):
            a[3] = float(l)
        a[4].add(so)
    return best, agg


def _collect_task(task):
    """Wrapper picklable para a passada 2 no ProcessPoolExecutor."""
    path, winners = task
    return collect_winners(path, winners)


def enrich(d, agg):
    """Aplica os agregados de Tc e a lista de fontes a um bloco de linhas."""
    a = d["formula_reduced"].map(agg)
    d = d.copy()
    d["Tc_K"] = [v[0] / v[1] if v[1] else np.nan for v in a]
    d["Tc_std"] = [float(np.sqrt(max(0.0, (v[2] / v[1]) - (v[0] / v[1]) ** 2)))
                   if v[1] > 1 else 0.0 for v in a]
    d["n_measurements"] = [v[1] for v in a]
    d["Tc_censoring_L"] = [v[3] for v in a]
    d["also_in"] = [",".join(sorted(v[4])) for v in a]
    return d


def collect_winners(path, winners):
    """Passada 2: devolve as linhas vencedoras desta parte.

    winners: formula -> row_idx (indice global da linha dentro da parte).
    """
    if not winners:
        return None
    df = pd.read_parquet(path)
    idx = sorted(set(winners.values()))
    return df.iloc[idx]


def consolidate(repo, holdout_family, seed, workers):
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.monotonic()
    log.info("baixando partes de %s", repo)
    local = snapshot_download(repo, repo_type="dataset",
                              allow_patterns="parts/*/*.parquet")
    parts = sorted(Path(local).glob("parts/*/*.parquet"))
    log.info("partes=%d workers=%d", len(parts), workers)

    # ---- passada 1: decide a linha vencedora e agrega Tc, por formula ----
    best = {}
    agg = {}
    t1 = time.monotonic()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (b, a) in enumerate(ex.map(scan_part, parts, chunksize=1)):
                for f, (s, r) in b.items():
                    cur = best.get(f)
                    if cur is None or s > cur[0]:
                        best[f] = (s, i, r)
                for f, v in a.items():
                    cur = agg.get(f)
                    if cur is None:
                        agg[f] = v
                    else:
                        cur[0] += v[0]
                        cur[1] += v[1]
                        cur[2] += v[2]
                        if not np.isnan(v[3]) and (np.isnan(cur[3]) or v[3] > cur[3]):
                            cur[3] = v[3]
                        cur[4] |= v[4]
                if (i + 1) % 50 == 0:
                    log.info("passada 1: %d/%d partes formulas=%d %.0fs",
                             i + 1, len(parts), len(best), time.monotonic() - t1)
    else:
        for i, p in enumerate(parts):
            b, a = scan_part(p)
            for f, (s, r) in b.items():
                cur = best.get(f)
                if cur is None or s > cur[0]:
                    best[f] = (s, i, r)
            for f, v in a.items():
                cur = agg.get(f)
                if cur is None:
                    agg[f] = v
                else:
                    cur[0] += v[0]
                    cur[1] += v[1]
                    cur[2] += v[2]
                    if not np.isnan(v[3]) and (np.isnan(cur[3]) or v[3] > cur[3]):
                        cur[3] = v[3]
                    cur[4] |= v[4]
            if (i + 1) % 50 == 0:
                log.info("passada 1: %d/%d partes formulas=%d %.0fs",
                         i + 1, len(parts), len(best), time.monotonic() - t1)
    log.info("passada 1 concluida formulas=%d em %.0fs",
             len(best), time.monotonic() - t1)

    # ---- passada 2: materializa so as vencedoras, em blocos para disco ----
    # O CIF e o que domina a memoria (3,2 M x ~1,1 KB = 3,4 GB). Manter o df
    # inteiro e depois fazer df[keep] duplica para ~8,5 GB e estoura os 16 GB
    # do cpu-basic. Aqui cada bloco e escrito no parquet e descartado, entao o
    # pico fica no tamanho de UM bloco.
    by_part = {}
    for f, (s, pi, ri) in best.items():
        by_part.setdefault(pi, {})[f] = ri
    log.info("passada 2: partes com vencedoras=%d", len(by_part))

    out = Path("/tmp/final")
    out.mkdir(parents=True, exist_ok=True)
    pq = out / "canonical.parquet"
    if pq.exists():
        pq.unlink()

    t2 = time.monotonic()
    written = 0
    writer = None
    seen = set()
    # A passada 2 e CPU-bound (decodificar parquet inteiro + pandas), entao roda
    # em processos. Cada worker devolve so as linhas vencedoras da sua parte; o
    # pai deduplica entre partes e escreve em blocos.
    tasks = [(parts[pi], by_part[pi]) for pi in sorted(by_part)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = ex.map(_collect_task, tasks, chunksize=1)
            for n, d in enumerate(it):
                if d is not None and not d.empty:
                    d = d[~d["formula_reduced"].isin(seen)]
                    if not d.empty:
                        seen.update(d["formula_reduced"].tolist())
                        d = enrich(d, agg)
                        d = d[[c for c in CANONICAL_COLUMNS if c in d.columns]]
                        if writer is None:
                            import pyarrow as pa
                            import pyarrow.parquet as pqw
                            writer = pqw.ParquetWriter(
                                pq, pa.Table.from_pandas(d, preserve_index=False).schema,
                                compression="zstd")
                        writer.write(pa.Table.from_pandas(d, preserve_index=False))
                        written += len(d)
                if (n + 1) % 50 == 0:
                    log.info("passada 2: %d/%d partes linhas=%d %.0fs",
                             n + 1, len(tasks), written, time.monotonic() - t2)
    else:
        for n, (p, w) in enumerate(tasks):
            d = collect_winners(p, w)
            if d is None or d.empty:
                continue
            d = d[~d["formula_reduced"].isin(seen)]
            if d.empty:
                continue
            seen.update(d["formula_reduced"].tolist())
            d = enrich(d, agg)
            d = d[[c for c in CANONICAL_COLUMNS if c in d.columns]]
            if writer is None:
                import pyarrow as pa
                import pyarrow.parquet as pqw
                writer = pqw.ParquetWriter(
                    pq, pa.Table.from_pandas(d, preserve_index=False).schema,
                    compression="zstd")
            writer.write(pa.Table.from_pandas(d, preserve_index=False))
            written += len(d)
            if (n + 1) % 50 == 0:
                log.info("passada 2: %d/%d partes linhas=%d %.0fs",
                         n + 1, len(tasks), written, time.monotonic() - t2)
    if writer is not None:
        writer.close()
    log.info("passada 2 concluida linhas=%d em %.0fs bytes=%d",
             written, time.monotonic() - t2, pq.stat().st_size)

    # O restante do pipeline (rotulos, splits, gate, audit) precisa das colunas
    # escalares, nao do CIF. Reler sem structure_cif mantem o df em ~0,8 GB.
    df = pd.read_parquet(pq, columns=[c for c in CANONICAL_COLUMNS
                                      if c != "structure_cif"])
    log.info("releitura sem cif linhas=%d mem=%.2f GB", len(df),
             df.memory_usage(deep=True).sum() / 2**30)
    agg = None
    best = None

    # ---- rotulos ----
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

    # ---- splits ----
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

    # ---- gate ----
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

    # ---- escrita ----
    # O parquet ja foi escrito em blocos na passada 2, com o CIF. Aqui so se
    # confere o resultado; reescrever exigiria ter o CIF em memoria de novo.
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
        "missing_rate": {p: round(float(df[p].isna().mean()), 4)
                         for p in PROPERTIES if p in df.columns},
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
    (out / "README.md").write_text(render_readme(audit))

    # ---- publicacao ----
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
           for f in [pq, out / "audit.json", out / "sample.jsonl", out / "README.md"]]
    HfApi().create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message="consolida canonico: " + str(len(df)) + " linhas")
    log.info("publicado em %.0fs total", time.monotonic() - t0)
    return audit


def render_readme(audit):
    L = ["# Delta-SuperCon — dataset canonico", "",
         "Gerado em " + audit["generated_at"] + ".", "",
         "## Fontes", "", "| fonte | linhas |", "|---|---|"]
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
    ap.add_argument("--workers", type=int, default=0,
                    help="processos na passada 1 (0 = cota do cgroup)")
    args = ap.parse_args()
    w = args.workers if args.workers > 0 else cgroup_cpus()
    log.info("workers=%d (cgroup=%d, os.cpu_count=%d)",
             w, cgroup_cpus(), os.cpu_count() or 0)
    audit = consolidate(args.repo, args.holdout_family, args.seed, w)
    print("ok: " + str(audit["rows"]) + " linhas", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
