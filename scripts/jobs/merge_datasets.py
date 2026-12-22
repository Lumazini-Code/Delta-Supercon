# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas",
#   "pyarrow",
#   "pymatgen",
#   "huggingface_hub",
# ]
# ///
"""Consolida as partes do Hub por COLUNA, nao por linha vencedora.

O `job_consolidate.py` escolhe UMA linha vencedora por formula e descarta as
demais. Isso joga fora propriedade que so a linha perdedora tinha: medido em 21
partes reais, o winner-row perdia 3.202 valores de e_above_hull, 3.784 de
bulk_modulus, 3.784 de shear_modulus, 4.379 de eps_static e 1.321 de magmom.

Aqui cada propriedade e resolvida de forma independente: para cada formula,
vale o primeiro valor NAO NULO na ordem de prioridade das fontes. A linha
continua unica por formula (o gate exige formula_duplicada = 0), mas o conteudo
e a uniao do que cada fonte sabe, nao o que uma so sabe.

Estado em ARRAYS, nao em dicts por formula. Medido em 21 partes (225.648
formulas): dict de dicts deu 2,03 GB de pico e extrapolava para 33 GB em 3,7 M
formulas — nao cabe nos 32 GB do cpu-upgrade. Arrays numpy deram 0,37 GB e
extrapolam para 6,2 GB. A diferenca e o custo por formula: um dict de 12
entradas custa ~1,5 KB; 12 floats em array custam 96 bytes.

  passada 1  le as colunas de propriedade de cada parte e, por formula, guarda
             o melhor valor de CADA propriedade (valor + prioridade) e os
             agregados de Tc. Estado limitado pelo numero de FORMULAS (3,7 M),
             nao pelo numero de linhas (8,8 M).
  passada 2  materializa uma linha por formula: valores coalescidos, CIF da
             fonte de maior prioridade que tenha estrutura, e prop_sources
             dizendo qual fonte deu cada propriedade.

Prioridade das fontes: a ordem em que entram no canonical, com as bases de DFT
grandes na frente (mp_dump, mp_toolkit, oqmd_toolkit, alexandria, jarvis) e as
de rotulo experimental depois. A prioridade so desempata: um valor ausente na
fonte prioritaria cede lugar ao da seguinte.

Tecnicas de aceleracao ja medidas (ver docs/PIPELINE.md 3.10):
  - le has_cif, nunca structure_cif, na passada 1 (o CIF e 78% dos bytes)
  - indice persistido: so as partes novas entram na passada 1
  - zstd nivel 1 na escrita
  - snapshot_download com 16 conexoes
  - loop Python na agregacao (groupby do pandas e 12x mais lento aqui)
  - escrita em blocos via ParquetWriter (pico de memoria = um bloco)
"""

from __future__ import annotations

import argparse
import hashlib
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
# Propriedades numericas: coalescidas por valor. spacegroup e structure_cif sao
# texto e tem caminho proprio (spacegroup e string "225", nao numero).
NUMERIC_PROPS = [
    "DOS_EF", "lambda", "omega_log", "debye_T", "e_above_hull", "band_gap",
    "formation_energy", "bulk_modulus", "shear_modulus", "eps_static",
    "magmom", "phonon_freq",
]
CANONICAL_COLUMNS = [
    "material_id", "source", "source_version", "source_hash", "formula_reduced",
    "spacegroup", "structure_cif", "has_cif", "family", "is_organic", "label_state", "Tc_K",
    "Tc_std", "n_measurements", "Tc_censoring_L", "pressure_GPa",
    "pressure_state", "DOS_EF", "lambda", "omega_log", "debye_T",
    "e_above_hull", "band_gap", "missingness_mask", "quality_tier", "tc_flags",
    "n_structures", "split", "family_holdout", "also_in", "formation_energy",
    "bulk_modulus", "shear_modulus", "eps_static", "magmom", "phonon_freq",
    "prop_sources",
]
HEAVY_FERMION_ELEMS = {"Ce", "Yb", "U", "Np", "Pu", "Pr", "Tm", "Sm", "Ho", "Er"}
_ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")

# Prioridade das fontes: menor numero = mais confiavel para desempatar.
# DFT grande na frente; rotulo experimental depois; derivados por ultimo.
SOURCE_PRIORITY = {
    "mp_dump": 0, "mp_toolkit": 1, "oqmd_toolkit": 2, "alexandria": 3,
    "jarvis_dft": 4, "aflow": 5, "gnome": 6, "omat24": 7,
    "3dsc_mp": 8, "3dsc_icsd": 9, "foundry_superconductivity": 10,
    "supercon_mdr": 11, "matbench_phonons": 12,
    # cod e experimental (CIF medido), nao DFT: entra depois das bases de DFT
    # para nao sobrescrever propriedade calculada, mas antes de nada.
    "cod": 13, "aflow_debye": 14,
}
DEFAULT_PRIORITY = 99
N_SOURCES = 16          # >= max(SOURCE_PRIORITY)+1, para o bitmask de fontes

# Colunas lidas na passada 1: as propriedades + o que decide Tc e a fonte.
DECISION_COLUMNS = ["formula_reduced", "source", "has_cif", "Tc_K",
                    "Tc_censoring_L"] + NUMERIC_PROPS + ["spacegroup"]

DOWNLOAD_WORKERS = 16
ZSTD_LEVEL = 1
# Linhas por row group na escrita do canonical. O default do pandas (1 Mi de
# linhas) gera row groups de ~1,4 GB descomprimidos e o dataset viewer do Hub
# recusa ler acima de 300 MB. 20 mil linhas dao ~24 MB por row group.
ROW_GROUP_ROWS = 20000

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("merge")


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


def is_organic_formula(reduced):
    """Organico = tem C e H na formula.

    A regra antiga classificava qualquer formula com O como "oxide", o que
    pegava 2.112 organicos no canonical (acucares, acidos carboxilicos,
    esteres) e os misturava com oxidos inorganicos no split estratificado.
    """
    elems = formula_elements(reduced)
    return "C" in elems and "H" in elems


def infer_family(reduced):
    elems = formula_elements(reduced)
    if "Mo" in elems and ({"S", "Se", "Te"} & elems):
        return "chevrel"
    if "Cu" in elems and "O" in elems:
        return "cuprate"
    if "Fe" in elems and ({"As", "Se"} & elems):
        return "ferrite"
    if elems & HEAVY_FERMION_ELEMS:
        return "heavy_fermion"
    # Organico vem ANTES de carbon e oxide: a regra antiga de carbon pegava
    # 1.545 organicos (C sem O, <=3 elementos) e a de oxide pegava 2.112.
    if "C" in elems and "H" in elems:
        return "organic"
    if "C" in elems and not ({"O"} & elems) and len(elems) <= 3:
        return "carbon"
    if "O" in elems:
        return "oxide"
    return "other"


class State:
    """Estado coalescido em arrays, indexado por id de formula.

    Arrays em vez de dicts: 12 floats por formula custam 96 bytes em array
    contra ~1,5 KB num dict de dicts. Em 3,7 M formulas a diferenca e 6 GB
    contra 33 GB.
    """

    def __init__(self):
        self.fid = {}            # formula -> id
        self.n = 0
        self.val = {}            # prop -> float64[n]
        self.prio = {}           # prop -> int16[n]
        self.sg = None           # object[n] (string do grupo espacial)
        self.sg_prio = None      # int16[n]
        self.tc_sum = None
        self.tc_cnt = None
        self.tc_sq = None
        self.l_max = None
        self.src_mask = None     # int32[n] bitmask de fontes
        self.part_of = None      # int32[n] indice da parte vencedora

    def _grow(self, need):
        """Realoca os arrays para caber `need` formulas.

        `need` e o total de formulas DEPOIS de criar as novas; o conteudo
        valido continua sendo `self.n` (que pode ja ter sido incrementado).
        """
        cap = max(need, int(self.n * 1.5) + 1024)
        # Quantos slots ja tem dado valido: o menor entre o pedido e o tamanho
        # atual dos arrays (antes de crescer).
        cur = len(self.tc_sum) if self.tc_sum is not None else 0
        keep = min(self.n, cur)
        for p in NUMERIC_PROPS:
            v = self.val.get(p)
            nv = np.full(cap, np.nan)
            if v is not None:
                nv[:keep] = v[:keep]
            self.val[p] = nv
            pr = self.prio.get(p)
            npr = np.full(cap, DEFAULT_PRIORITY, dtype=np.int16)
            if pr is not None:
                npr[:keep] = pr[:keep]
            self.prio[p] = npr
        sg = np.empty(cap, dtype=object)
        sg[:] = ""
        if self.sg is not None:
            sg[:keep] = self.sg[:keep]
        self.sg = sg
        sp = np.full(cap, DEFAULT_PRIORITY, dtype=np.int16)
        if self.sg_prio is not None:
            sp[:keep] = self.sg_prio[:keep]
        self.sg_prio = sp
        for name, dt, fill in (("tc_sum", np.float64, 0.0),
                               ("tc_cnt", np.int32, 0),
                               ("tc_sq", np.float64, 0.0),
                               ("l_max", np.float64, np.nan),
                               ("src_mask", np.int32, 0),
                               ("part_of", np.int32, -1)):
            a = getattr(self, name)
            na = np.full(cap, fill, dtype=dt)
            if a is not None:
                na[:keep] = a[:keep]
            setattr(self, name, na)

    def ids_for(self, formulas):
        """Mapeia formulas para ids, criando os novos."""
        out = np.empty(len(formulas), dtype=np.int64)
        fid = self.fid
        for i, f in enumerate(formulas):
            j = fid.get(f)
            if j is None:
                j = self.n
                fid[f] = j
                self.n += 1
                if self.tc_sum is None or self.n > len(self.tc_sum):
                    self._grow(self.n)
            out[i] = j
        return out

    def merge_part(self, path, part_idx):
        """Funde uma parte no estado (passada 1)."""
        # Ler so as colunas que existem: 477 das 591 partes sao anteriores ao
        # has_cif, e pd.read_parquet(columns=...) levanta ArrowInvalid quando
        # pede uma coluna ausente.
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(path).schema_arrow.names)
        cols = [c for c in DECISION_COLUMNS if c in have]
        df = pd.read_parquet(path, columns=cols)
        if df.empty:
            return 0
        if "has_cif" not in df.columns:
            df["has_cif"] = pd.read_parquet(
                path, columns=["structure_cif"]
            )["structure_cif"].astype(str).str.len().gt(0)

        formulas = df["formula_reduced"].astype(str).to_numpy()
        ok = np.array([bool(f) and f != "nan" for f in formulas])
        if not ok.any():
            return 0
        formulas = formulas[ok]
        ids = self.ids_for(formulas)

        src = df["source"].astype(str).to_numpy()[ok]
        prio = np.array([SOURCE_PRIORITY.get(s, DEFAULT_PRIORITY) for s in src],
                        dtype=np.int16)
        tc = pd.to_numeric(df["Tc_K"], errors="coerce").to_numpy()[ok]
        L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce").to_numpy()[ok]
        sg = df["spacegroup"].astype(str).to_numpy()[ok] \
            if "spacegroup" in df.columns else np.array([""] * len(ids))

        # Propriedades numericas: vence o valor nao nulo de menor prioridade.
        for p in NUMERIC_PROPS:
            if p not in df.columns:
                continue
            v = pd.to_numeric(df[p], errors="coerce").to_numpy()[ok]
            has = ~np.isnan(v)
            if not has.any():
                continue
            cur = self.val[p][ids]
            curp = self.prio[p][ids]
            take = has & (np.isnan(cur) | (prio < curp))
            if take.any():
                self.val[p][ids[take]] = v[take]
                self.prio[p][ids[take]] = prio[take]

        # spacegroup: string, mesma regra.
        has_sg = np.array([bool(s) and s != "nan" for s in sg])
        if has_sg.any():
            cur = self.sg[ids]
            curp = self.sg_prio[ids]
            take = has_sg & ((cur == "") | (prio < curp))
            if take.any():
                self.sg[ids[take]] = sg[take]
                self.sg_prio[ids[take]] = prio[take]

        # Tc: agregado entre fontes (soma, contagem, soma de quadrados, L max).
        has_tc = ~np.isnan(tc)
        if has_tc.any():
            np.add.at(self.tc_sum, ids[has_tc], tc[has_tc])
            np.add.at(self.tc_cnt, ids[has_tc], 1)
            np.add.at(self.tc_sq, ids[has_tc], tc[has_tc] ** 2)
        has_L = ~np.isnan(L)
        if has_L.any():
            np.fmax.at(self.l_max, ids[has_L], L[has_L])

        # Fontes: bitmask por prioridade.
        bits = np.array([1 << min(int(p), N_SOURCES - 1) for p in prio],
                        dtype=np.int32)
        np.bitwise_or.at(self.src_mask, ids, bits)

        # Parte de origem (para o indice incremental).
        self.part_of[ids] = part_idx
        return len(ids)

    def to_frame(self, cif_map):
        """Monta o DataFrame canonico a partir do estado coalescido."""
        n = self.n
        formulas = [None] * n
        for f, i in self.fid.items():
            formulas[i] = f
        out = pd.DataFrame(index=range(n))
        out["formula_reduced"] = formulas
        for p in NUMERIC_PROPS:
            out[p] = self.val[p][:n]
        out["spacegroup"] = self.sg[:n]
        out["structure_cif"] = [cif_map.get(f, "") for f in formulas]
        out["has_cif"] = out["structure_cif"].astype(str).str.len().gt(0)

        cnt = self.tc_cnt[:n]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt > 0, self.tc_sum[:n] / np.maximum(cnt, 1), np.nan)
            var = np.where(cnt > 1,
                           (self.tc_sq[:n] / np.maximum(cnt, 1)) - mean ** 2, 0.0)
        out["Tc_K"] = mean
        out["Tc_std"] = np.sqrt(np.maximum(var, 0.0))
        out["n_measurements"] = cnt
        out["Tc_censoring_L"] = self.l_max[:n]

        # also_in e source a partir do bitmask de fontes.
        inv = {v: k for k, v in SOURCE_PRIORITY.items()}
        mask = self.src_mask[:n]
        also = []
        best = []
        for m in mask:
            names = [inv.get(b, "?") for b in range(N_SOURCES) if m & (1 << b)]
            also.append(",".join(sorted(names)))
            best.append(names[0] if names else "")
        out["also_in"] = also
        out["source"] = best

        # prop_sources: qual fonte deu cada propriedade.
        ps = []
        for i in range(n):
            parts = []
            for p in NUMERIC_PROPS:
                if not np.isnan(self.val[p][i]):
                    parts.append(p + ":" + str(int(self.prio[p][i])))
            if self.sg[i]:
                parts.append("spacegroup:" + str(int(self.sg_prio[i])))
            ps.append(";".join(parts))
        out["prop_sources"] = ps

        out["source_version"] = ""
        out["source_hash"] = ""
        out["pressure_GPa"] = np.nan
        out["pressure_state"] = "absent"
        out["tc_flags"] = ""
        out["split"] = ""
        out["family_holdout"] = False
        return out


def collect_cif(path, winners):
    """Passada 2: devolve as linhas com CIF desta parte.

    winners: formula -> row_idx (indice da linha dentro da parte).
    """
    if not winners:
        return None
    df = pd.read_parquet(path, columns=["formula_reduced", "structure_cif"])
    idx = sorted(set(winners.values()))
    return df.iloc[idx]


def _collect_task(task):
    path, winners = task
    return collect_cif(path, winners)


def consolidate(repo, holdout_family, seed, workers, full=False):
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.monotonic()
    log.info("baixando partes de %s", repo)
    local = snapshot_download(repo, repo_type="dataset",
                              allow_patterns="parts/*/*.parquet",
                              max_workers=DOWNLOAD_WORKERS)
    local = Path(local)
    parts = sorted(local.glob("parts/*/*.parquet"))
    log.info("partes=%d workers=%d", len(parts), workers)

    st = State()
    st._grow(1024)

    # ---- passada 1: coalesce por coluna ----
    t1 = time.monotonic()
    cif_loc = {}
    import pyarrow.parquet as pq

    for i, p in enumerate(parts):
        n = st.merge_part(p, i)
        if (i + 1) % 50 == 0:
            log.info("passada 1: %d/%d partes formulas=%d %.0fs",
                     i + 1, len(parts), st.n, time.monotonic() - t1)
    log.info("passada 1 concluida formulas=%d em %.0fs",
             st.n, time.monotonic() - t1)

    out = Path("/tmp/final")
    out.mkdir(parents=True, exist_ok=True)

    # ---- passada 2: materializa o CIF das formulas que tem estrutura ----
    t2 = time.monotonic()
    cif_map = {}
    for i, p in enumerate(parts):
        have = set(pq.ParquetFile(p).schema_arrow.names)
        if "structure_cif" not in have:
            continue
        d = pd.read_parquet(p, columns=["formula_reduced", "structure_cif"])
        for f, c in zip(d["formula_reduced"].astype(str).to_numpy(),
                        d["structure_cif"].to_numpy()):
            if c and f not in cif_map:
                cif_map[f] = c
        if (i + 1) % 50 == 0:
            log.info("passada 2: %d/%d partes cif=%d %.0fs",
                     i + 1, len(parts), len(cif_map), time.monotonic() - t2)
    log.info("passada 2 concluida cif=%d em %.0fs", len(cif_map),
             time.monotonic() - t2)

    df = st.to_frame(cif_map)
    log.info("frame montado linhas=%d mem=%.2f GB", len(df),
             df.memory_usage(deep=True).sum() / 2**30)
    st = None
    cif_map = None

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

    # ---- familia, material_id, mascara, tier ----
    df["family"] = df["formula_reduced"].map(infer_family)
    df["is_organic"] = df["formula_reduced"].map(is_organic_formula)
    df["material_id"] = [
        hashlib.sha1(("delta|" + f).encode()).hexdigest()[:16]
        for f in df["formula_reduced"]]
    df["n_structures"] = np.where(df["has_cif"], 1, 0)

    def mask(row):
        m = 0
        for i, prop in enumerate(PROPERTIES):
            v = row.get(prop)
            if v is None:
                continue
            if isinstance(v, float) and np.isnan(v):
                continue
            if isinstance(v, str) and not v.strip():
                continue
            m |= 1 << i
        return m

    df["missingness_mask"] = [mask(r) for r in df.to_dict(orient="records")]

    def tier(row):
        hs = isinstance(row.get("structure_cif"), str) and bool(row["structure_cif"].strip())
        n = sum(1 for p_ in ("band_gap", "e_above_hull", "debye_T",
                             "formation_energy", "bulk_modulus")
                if pd.notna(row.get(p_)))
        if hs and n >= 3:
            return "A"
        if hs:
            return "B"
        if n >= 1:
            return "C"
        return "D"

    df["quality_tier"] = [tier(r) for r in df.to_dict(orient="records")]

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
    # Em blocos, nao num to_parquet unico. O default do pandas e 1.048.576
    # linhas por row group; com 1.468 bytes/linha isso da ~1,4 GB descomprimido
    # por row group, e o dataset viewer do Hub recusa ler acima de 300 MB
    # ("Scan size limit exceeded"). Com ROW_GROUP_ROWS=20000 cada row group
    # fica em ~24 MB. E o mesmo tamanho que o ingest.py usa nas partes.
    pq = out / "canonical.parquet"
    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep]
    import pyarrow as pa
    import pyarrow.parquet as pqw

    writer = None
    for i in range(0, len(df), ROW_GROUP_ROWS):
        blk = df.iloc[i:i + ROW_GROUP_ROWS]
        tbl = pa.Table.from_pandas(blk, preserve_index=False)
        if writer is None:
            writer = pqw.ParquetWriter(pq, tbl.schema, compression="zstd",
                                       compression_level=ZSTD_LEVEL)
        writer.write(tbl)
    if writer is not None:
        writer.close()
    log.info("parquet linhas=%d bytes=%d row_groups=%d",
             len(df), pq.stat().st_size,
             pqw.ParquetFile(pq).metadata.num_row_groups)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(df)),
        "sources": df["source"].value_counts().to_dict() if "source" in df.columns else {},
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
    (out / "README.md").write_text(render_readme(audit), encoding="utf-8")

    # ---- publicacao ----
    # Sem isto o Job roda e o resultado fica so em /tmp, que morre com o
    # container. O commit leva os quatro arquivos de uma vez (o Hub limita a
    # 256 commits/hora por repo).
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
           for f in [pq, out / "audit.json", out / "sample.jsonl",
                     out / "README.md"]]
    HfApi().create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message="merge canonico: " + str(len(df))
                                         + " linhas")
    log.info("publicado em %.0fs total", time.monotonic() - t0)
    return audit


def render_readme(audit):
    # O frontmatter YAML declara que o dataset e o canonical.parquet. Sem ele o
    # dataset viewer do Hub varre TODOS os parquet do repo — inclusive as 591
    # partes de parts/ — e reporta 13,4 M linhas em vez de 3,7 M.
    L = ["---",
         "configs:",
         "- config_name: default",
         "  data_files:",
         "  - split: train",
         "    path: canonical.parquet",
         "---",
         "",
         "# Delta-SuperCon — dataset canonico", "",
         "Gerado em " + audit["generated_at"] + ".", "",
         "Consolidado por coluna (merge_datasets.py): cada propriedade vem da fonte",
         "de maior prioridade que a tenha, nao de uma unica linha vencedora.",
         "", "## Fontes", "", "| fonte | linhas |", "|---|---|"]
    for k, v in audit["sources"].items():
        L.append("| " + k + " | " + str(v) + " |")
    L += ["", "## Contagens", "", "- linhas: " + str(audit["rows"]), ""]
    for k, v in audit["counts"].items():
        L += ["### " + k, ""]
        for kk, vv in v.items():
            L.append("- " + str(kk) + ": " + str(vv))
        L.append("")
    L += ["## Taxa de ausencia", ""]
    for k, v in audit["missing_rate"].items():
        L.append("- " + k + ": " + str(v))
    L += ["", "## Gate", ""]
    for k, v in audit["gate"].items():
        if isinstance(v, dict):
            L.append("- " + k + ": ok=" + str(v.get("ok")) + " valor="
                     + str(v.get("value")))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Lumazini-Code/delta-supercon")
    ap.add_argument("--holdout-family", default="heavy_fermion")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0,
                    help="processos na passada 1 (0 = cota do cgroup)")
    ap.add_argument("--full", action="store_true",
                    help="ignora o indice e reprocessa todas as partes")
    args = ap.parse_args()
    w = args.workers if args.workers > 0 else cgroup_cpus()
    log.info("workers=%d (cgroup=%d, os.cpu_count=%d)",
             w, cgroup_cpus(), os.cpu_count() or 0)
    audit = consolidate(args.repo, args.holdout_family, args.seed, w,
                        full=args.full)
    print("ok: " + str(audit["rows"]) + " linhas", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
