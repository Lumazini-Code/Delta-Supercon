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
  - o CIF NUNCA fica em memoria: e gravado em baldes por bloco de linha e
    lido de volta so o balde do bloco que esta sendo escrito (118,5 GB de
    structure_cif descomprimido, 106,2 GB so do COD)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import gc
import shutil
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
    # mp_train e o MP v2022.10.28 (mesma base do mp_dump, cobertura maior):
    # vem logo depois dele, para nao sobrescrever o que o mp_dump ja tem mas
    # ganhar das demais bases de DFT.
    "mp_dump": 0, "mp_train": 1, "mp_toolkit": 2, "oqmd_toolkit": 3,
    "alexandria": 4, "jarvis_dft": 5, "aflow": 6, "gnome": 7, "omat24": 8,
    "3dsc_mp": 9, "3dsc_icsd": 10, "foundry_superconductivity": 11,
    "supercon_mdr": 12, "matbench_phonons": 13,
    # cod e experimental (CIF medido), nao DFT: entra depois das bases de DFT
    # para nao sobrescrever propriedade calculada, mas antes de nada.
    "cod": 14, "aflow_debye": 15,
    # jarvis_edos e o DOS eletronico do JARVIS (coluna DOS_EF): mesma base do
    # jarvis_dft, so que a propriedade vem de outro arquivo do figshare.
    "jarvis_edos": 16,
    # phonondb.org: fonons de primeira ordem (debye_T, phonon_freq) de 4.000
    # materiais do OQMD/MP/Alexandria.
    "phonondb": 17,
    # MP Phonon Database v1.1 (Zenodo 20196565): fonons do MP, 26.413
    # materiais. Mesma base do mp_dump/mp_train, propriedade de fonon.
    "mp_phonon": 18,
    # UCI (Hamidieh 2018): rotulos de Tc, so composicao (sem CIF). Entra
    # depois das fontes com estrutura para nao sobrescrever Tc medido com
    # estrutura por um rotulo de composicao.
    "uci": 19,
    # SCQuest (MaterialsAtlas): compilacao de literatura com lambda, wlog_K,
    # pressure_GPa e Tc ate 473 K. Entra depois das bases de DFT grandes.
    "scquest": 20,
    # SCDB (isspfml.cn): Tc experimental com DOI, pressao de medicao e Tc sob
    # pressao (0-500 GPa). Sem CIF; entra depois das fontes com estrutura.
    "scdb": 21,
    # HTSC-2025: 140 estruturas (CIF) de supercondutores previstos por DFT,
    # sem Tc medido. Entra depois das fontes com Tc experimental.
    "htsc2025": 22,
    # Cerqueira et al. (arXiv 2403.13496): 59 hidretos com lambda, omega_log e
    # E_hull calculados por DFPT. Sem Tc medido; e fonte de propriedade.
    "cerqueira_hydride": 23,
    # NOMAD (nomad-lab.eu): DFT de literatura (VASP/Gaussian/FHI-aims) com
    # band_gap, DOS, energia de Fermi, VBM/CBM, estrutura de bandas, Wyckoff.
    # Entra depois das bases de DFT grandes: e compilacao de terceiros, sem
    # Tc/lambda/omega_log. 19,4 M entradas, 6,3 M com band_gap.
    "nomad": 24,
}
DEFAULT_PRIORITY = 99
N_SOURCES = 25          # >= max(SOURCE_PRIORITY)+1, para o bitmask de fontes

# Colunas lidas na passada 1: as propriedades + o que decide Tc e a fonte.
# pressure_GPa entra aqui e e coalescida como Tc (max entre fontes): ela nao
# e uma "propriedade" do PROPERTIES (nao tem bit no missingness_mask), mas
# precisa ser lida na passada 1 — antes ficava fora e o to_frame escrevia NaN
# fixo, entao 100% do canonical saia sem pressao.
DECISION_COLUMNS = ["formula_reduced", "source", "has_cif", "Tc_K",
                    "Tc_censoring_L", "pressure_GPa"] + NUMERIC_PROPS + ["spacegroup"]

DOWNLOAD_WORKERS = 16
ZSTD_LEVEL = 1
# Linhas por row group na escrita do canonical. O default do pandas (1 Mi de
# linhas) gera row groups de ~1,4 GB descomprimidos e o dataset viewer do Hub
# recusa ler acima de 300 MB. 20 mil linhas dao ~24 MB por row group.
ROW_GROUP_ROWS = 20000
# Linhas por bloco do arquivo temporario de CIF (passada 2). O CIF e grande
# (mediana 33 KB), entao um bloco de 500 linhas ja e ~30 MB de texto.
# Linhas por lote na leitura das partes na passada 2 (pico de RAM).
CIF_BATCH_ROWS = 200
# Orcamento de CIF por shard do canonical (commitado ao Hub). ~20 shards no
# total em vez de uma parte por shard (limite de 256 commits/hora do Hub).
SHARD_BYTES = 1200 * 2**20
# Orcamento de bytes de CIF por row group do canonical. O dataset viewer do Hub
# recusa row group acima de 300 MB descomprimidos ("Scan size limit exceeded");
# 150 MB deixa folga para as outras 36 colunas.
CIF_ROW_BUDGET = 150 * 2**20

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stderr)
log = logging.getLogger("merge")


def _rss_gb():
    """Pico/atual de RSS do processo, em GB (para o log de memoria)."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:
        return -1.0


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
    # Hidreto: H sem C e sem O. Sem esta regra os hidretos (LuH, LaH10, H3S)
    # caem em "other" e o split por familia nao consegue esconde-los; O fica
    # de fora porque hidroxido/agua nao e hidreto.
    if "H" in elems and "C" not in elems and "O" not in elems:
        return "hydride"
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
        # has_cif[n] e cif_prio[n]: a passada 2 precisa saber QUAIS formulas
        # tem estrutura e de QUAL parte puxar o texto. Guardar isso em array
        # evita manter o CIF em memoria (medido: 118,5 GB descomprimido em
        # todas as partes, 106,2 GB so no COD).
        self.has_cif = None
        self.cif_prio = None
        self.cif_part = None     # int32[n] parte que tem o CIF vencedor
        # pressao maxima medida (GPa) e a prioridade da fonte que a deu: o
        # to_frame escrevia NaN fixo e 100% do canonical saia sem pressao.
        self.press_max = None
        self.press_prio = None
        # tc_prio[n]: prioridade da fonte que deu o Tc (para prop_sources).
        self.tc_prio = None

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
                               ("part_of", np.int32, -1),
                               ("has_cif", np.bool_, False),
                               ("cif_prio", np.int16, DEFAULT_PRIORITY),
                               ("cif_part", np.int32, -1),
                               ("press_max", np.float64, np.nan),
                               ("press_prio", np.int16, DEFAULT_PRIORITY),
                               ("tc_prio", np.int16, DEFAULT_PRIORITY)):
            a = getattr(self, name)
            na = np.full(cap, fill, dtype=dt)
            if a is not None:
                na[:keep] = a[:keep]
            setattr(self, name, na)

    def formula_of(self, idx):
        """Formula do id (inverso de fid).

        O cache e invalidado se o numero de formulas mudou: _grow nao mexe
        nele, e usar uma lista de tamanho antigo leria indice errado.
        """
        inv = getattr(self, "_inv", None)
        if inv is None or len(inv) != self.n:
            inv = [""] * self.n
            for f, i in self.fid.items():
                if i < self.n:
                    inv[i] = f
            self._inv = inv
        return inv[idx]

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

    def merge_part(self, opener, part_idx):
        """Funde uma parte no estado (passada 1).

        Recebe um OPENER (callable -> file object), nao um Path: as partes sao
        lidas em streaming do Hub, sem baixar as 33 GB para o disco do Job
        (storage limitado a 50 GB). O opener e chamado a cada leitura porque
        cada ParquetFile consome o arquivo desde o inicio.
        """
        # Ler so as colunas que existem: 477 das 591 partes sao anteriores ao
        # has_cif, e pd.read_parquet(columns=...) levanta ArrowInvalid quando
        # pede uma coluna ausente.
        import pyarrow.parquet as pq

        with opener() as fh:
            have = set(pq.ParquetFile(fh).schema_arrow.names)
        cols = [c for c in DECISION_COLUMNS if c in have]
        with opener() as fh:
            df = pd.read_parquet(fh, columns=cols)
        if df.empty:
            return 0
        if "has_cif" not in df.columns:
            if "structure_cif" in have:
                # Streaming: ler a coluna structure_cif de uma vez estouraria a
                # memoria nas partes do COD (row group de 2,9 GB descomprimido).
                flags = []
                with opener() as fh:
                    for d in pq.ParquetFile(fh).iter_batches(
                            batch_size=CIF_BATCH_ROWS,
                            columns=["structure_cif"]):
                        flags += [bool(c) for c in
                                  d.column(0).to_pylist()]
                df["has_cif"] = np.array(flags[:len(df)], dtype=bool)
            else:
                # Fonte sem estrutura (NOMAD: so escalares de DFT). Sem a
                # coluna, o fallback acima levantaria ArrowInvalid.
                df["has_cif"] = np.zeros(len(df), dtype=bool)

        formulas = df["formula_reduced"].astype(str).to_numpy()
        ok = np.array([bool(f) and f != "nan" for f in formulas])
        if not ok.any():
            return 0
        formulas = formulas[ok]
        ids = self.ids_for(formulas)

        src = df["source"].astype(str).to_numpy()[ok]
        prio = np.array([SOURCE_PRIORITY.get(s, DEFAULT_PRIORITY) for s in src],
                        dtype=np.int16)
        # Fonte sem rotulo de Tc (NOMAD) nao traz as colunas: NaN, nao erro.
        tc = (pd.to_numeric(df["Tc_K"], errors="coerce").to_numpy()[ok]
              if "Tc_K" in df.columns else np.full(len(ids), np.nan))
        L = (pd.to_numeric(df["Tc_censoring_L"], errors="coerce").to_numpy()[ok]
             if "Tc_censoring_L" in df.columns else np.full(len(ids), np.nan))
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
        # Tc <= 0 nao e medicao: fonte que grava 0 para "sem transicao" inflaria
        # a contagem e ensinaria Tc=0 (PROJECT 3). O sinal real e a censura L.
        zero_tc = ~np.isnan(tc) & (tc <= 0)
        if zero_tc.any():
            log.warning("tc_zero_ignorado rows=%d (fonte=%s)", int(zero_tc.sum()),
                        str(df["source"].to_numpy()[ok][zero_tc][0]) if "source" in df.columns else "?")
        has_tc = ~np.isnan(tc) & (tc > 0)
        if has_tc.any():
            np.add.at(self.tc_sum, ids[has_tc], tc[has_tc])
            np.add.at(self.tc_cnt, ids[has_tc], 1)
            np.add.at(self.tc_sq, ids[has_tc], tc[has_tc] ** 2)
            # Prioridade da fonte que deu o Tc (menor vence): vai para o
            # prop_sources, senao nao da para saber de onde veio o rotulo.
            curp = self.tc_prio[ids[has_tc]]
            better = prio[has_tc] < curp
            if better.any():
                self.tc_prio[ids[has_tc][better]] = prio[has_tc][better]
        has_L = ~np.isnan(L)
        if has_L.any():
            np.fmax.at(self.l_max, ids[has_L], L[has_L])

        # Pressao: maior valor entre as fontes (como L), com prioridade.
        if "pressure_GPa" in df.columns:
            pr = pd.to_numeric(df["pressure_GPa"], errors="coerce").to_numpy()[ok]
            has_pr = ~np.isnan(pr) & (pr > 0)
            if has_pr.any():
                cur = self.press_max[ids[has_pr]]
                curp = self.press_prio[ids[has_pr]]
                take = np.isnan(cur) | (pr[has_pr] > cur) | (prio[has_pr] < curp)
                if take.any():
                    sel = ids[has_pr][take]
                    self.press_max[sel] = pr[has_pr][take]
                    self.press_prio[sel] = prio[has_pr][take]

        # Fontes: bitmask por prioridade.
        bits = np.array([1 << min(int(p), N_SOURCES - 1) for p in prio],
                        dtype=np.int32)
        np.bitwise_or.at(self.src_mask, ids, bits)

        # Parte de origem (para o indice incremental).
        self.part_of[ids] = part_idx

        # Marca quais formulas tem CIF e de qual prioridade ele veio: a passada
        # 2 so le o texto do CIF das formulas marcadas e da parte vencedora.
        if "has_cif" in df.columns:
            hc = df["has_cif"].astype(bool).to_numpy()[ok]
        else:
            hc = np.zeros(len(ids), dtype=bool)
        if hc.any():
            take = hc & ((~self.has_cif[ids]) | (prio < self.cif_prio[ids]))
            if take.any():
                self.has_cif[ids[take]] = True
                self.cif_prio[ids[take]] = prio[take]
                self.cif_part[ids[take]] = part_idx
        return len(ids)

    def to_frame(self):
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
        # O texto do CIF NAO entra aqui: sao 118,5 GB descomprimidos (106,2 GB
        # so do COD). A coluna e preenchida na escrita, bloco a bloco, pelo
        # arquivo de baldes da passada 2.
        out["structure_cif"] = ""
        out["has_cif"] = self.has_cif[:n]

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

        # prop_sources: qual fonte deu cada propriedade. Tc e pressao entram
        # tambem: sem isso nao da para saber de onde veio o rotulo (o campo
        # source e a fonte de maior prioridade que contribuiu QUALQUER coisa).
        ps = []
        for i in range(n):
            parts = []
            for p in NUMERIC_PROPS:
                if not np.isnan(self.val[p][i]):
                    parts.append(p + ":" + str(int(self.prio[p][i])))
            if self.sg[i]:
                parts.append("spacegroup:" + str(int(self.sg_prio[i])))
            if cnt[i] > 0:
                parts.append("Tc_K:" + str(int(self.tc_prio[i])))
            if not np.isnan(self.press_max[i]):
                parts.append("pressure_GPa:" + str(int(self.press_prio[i])))
            ps.append(";".join(parts))
        out["prop_sources"] = ps

        out["source_version"] = ""
        out["source_hash"] = ""
        out["pressure_GPa"] = self.press_max[:n]
        # Mesma regra do finalize_part do ingest: measured quando ha pressao,
        # ambient para supercondutor sem pressao medida, absent no resto.
        # label_state ainda nao existe aqui (o consolidate o cria depois do
        # filtro de Tc implausivel); cnt > 0 e o mesmo criterio de
        # supercondutor, e o consolidate recalcula o estado no fim.
        out["pressure_state"] = np.where(
            ~np.isnan(self.press_max[:n]) & (self.press_max[:n] > 0),
            "measured",
            np.where(cnt > 0, "ambient", "absent"))
        out["tc_flags"] = ""
        out["split"] = ""
        out["family_holdout"] = False
        return out


def _list_parts(repo):
    """Lista as partes do repo sem baixar nada (só o nome no Hub)."""
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id=repo, repo_type="dataset")
    return sorted(f for f in files
                  if f.startswith("parts/") and f.endswith(".parquet"))


def _fetch_part(repo, remote, dest):
    """Baixa UMA parte para dest, reaproveitando o cache do Hub.

    O snapshot_download de todas as partes (33 GB) + os CIFs em disco estoura
    o storage de 50 GB do flavor. Baixar uma por vez e apagar depois mantém o
    disco em ~uma parte.
    """
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=remote)
    shutil.copyfile(p, dest)
    return dest


def consolidate(repo, holdout_family, seed, workers, full=False):
    from huggingface_hub import HfApi

    t0 = time.monotonic()
    log.info("partes de %s (uma por vez, sem snapshot)", repo)
    part_files = _list_parts(repo)
    n_parts = len(part_files)
    log.info("partes=%d workers=%d", n_parts, workers)

    st = State()
    st._grow(1024)

    # ---- passada 1: coalesce por coluna ----
    t1 = time.monotonic()
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    prefix = "datasets/" + repo + "/"

    def opener(remote):
        """Abre a parte em streaming do Hub (sem baixar para o disco)."""
        return fs.open(prefix + remote, "rb")

    for i, remote in enumerate(part_files):
        st.merge_part(lambda: opener(remote), i)
        if (i + 1) % 50 == 0:
            log.info("passada 1: %d/%d partes formulas=%d %.0fs",
                     i + 1, n_parts, st.n, time.monotonic() - t1)
    log.info("passada 1 concluida formulas=%d em %.0fs",
             st.n, time.monotonic() - t1)

    out = Path("/tmp/final")
    out.mkdir(parents=True, exist_ok=True)

    df = st.to_frame();
    log.info("frame montado linhas=%d mem=%.2f GB", len(df),
             df.memory_usage(deep=True).sum() / 2**30)
    # cif_part[id] diz de qual parte vem o CIF vencedor daquela formula. E o
    # que permite escrever o canonical em shards: cada shard agrupa as linhas
    # cujo CIF veio da mesma parte, entao a parte e lida UMA vez e o shard sai
    # com o CIF embutido, commitado e apagado do disco na hora.
    cif_part = st.cif_part[:st.n].copy()
    st = None

    # ---- rotulos ----
    tc = pd.to_numeric(df["Tc_K"], errors="coerce")
    L = pd.to_numeric(df["Tc_censoring_L"], errors="coerce")
    # Tc <= 0 nao e medicao: zero vem de fonte que grava 0 para "sem transicao"
    # e, deixado passar, ensina Tc=0 ao modelo (PROJECT 3). Vira NaN; o sinal
    # real dessas linhas e a censura L, que fica intacta.
    n_zero = int((tc.notna() & (tc <= 0)).sum())
    if n_zero:
        log.warning("tc_zero_anulado rows=%d", n_zero)
    df["Tc_K"] = tc.where(tc > 0)
    tc = df["Tc_K"]
    df["label_state"] = np.where(
        tc.notna() & (tc > 0), "superconductor",
        np.where(L.notna() & (L > 0), "confirmed_non_sc", "unidentified"))
    # Override manual de Tc: LuH vinha com 294 K do supercon_mdr (prioridade 12)
    # mas lambda=0,53 e omega_log=250 do scquest (prioridade 20) preveem ~3,9 K
    # por Allen-Dynes, e LuH nao tem Tc 294 K na literatura. Substitui pelo
    # valor previsto e marca em tc_flags para nao se perder o rastro.
    TLC_OVERRIDE = {"LuH": 3.9}
    for formula, novo in TLC_OVERRIDE.items():
        m = df["formula_reduced"].astype(str) == formula
        if m.any():
            log.warning("Tc override %s: %s -> %s", formula,
                        df.loc[m, "Tc_K"].tolist(), novo)
            df.loc[m, "Tc_K"] = novo
            df.loc[m, "tc_flags"] = "tc_override_manual"
    tc = df["Tc_K"]

    has_h = df["formula_reduced"].map(lambda f: "H" in formula_elements(str(f)))
    press = pd.to_numeric(df["pressure_GPa"], errors="coerce").fillna(0) > 0
    bad = (tc > 150) & ~has_h & ~press
    if bad.any():
        log.warning("Tc implausivel removido rows=%d", int(bad.sum()))
        df.loc[bad, "tc_flags"] = "tc_implausivel"
        df.loc[bad, "Tc_K"] = np.nan
        df.loc[bad, "label_state"] = "unidentified"
    log.info("rotulos %s", df["label_state"].value_counts().to_dict())

    # pressure_state depois do filtro de Tc implausivel: quem perdeu o rotulo
    # deixa de ser "ambient" e volta a "absent".
    df["pressure_state"] = np.where(
        pd.to_numeric(df["pressure_GPa"], errors="coerce").fillna(0) > 0,
        "measured",
        np.where(df["label_state"] == "superconductor", "ambient", "absent"))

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
            # structure_cif nao esta no df (so e lido na escrita): usa has_cif.
            if prop == "structure_cif":
                if bool(row.get("has_cif")):
                    m |= 1 << i
                continue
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
        # has_cif, nao o texto: o CIF so e lido na escrita do parquet.
        hs = bool(row.get("has_cif"))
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

    # ---- escrita incremental: um shard por parte, commitado na hora ----
    # O CIF vencedor soma ~100 GB crus (o COD sozinho tem 106 GB de
    # structure_cif descomprimido, 210 KB por linha). Gravar tudo em disco antes
    # de commitar estoura o storage de 50 GB do flavor: o Job foi evicted na
    # parte 437/692 com os baldes .zbin cheios. Aqui o canonical e dividido em
    # shards por PARTE DE ORIGEM do CIF (cif_part): cada parte e lida uma vez,
    # em streaming do Hub, e os shards dela saem com o CIF embutido, sao
    # commitados e apagados do disco na sequencia. O disco fica com um shard.
    import pyarrow as pa
    import pyarrow.parquet as pqw
    from huggingface_hub import CommitOperationAdd

    keep = [c for c in CANONICAL_COLUMNS if c in df.columns]
    df = df[keep]
    shards = out / "shards"
    if shards.exists():
        shutil.rmtree(shards)
    shards.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # Linhas do canonical agrupadas pela parte que tem o seu CIF. As formulas
    # sem CIF (cif_part < 0) nao precisam de parte: vao num shard proprio com
    # structure_cif vazio.
    has_cif = df["has_cif"].to_numpy() if "has_cif" in df.columns else None
    grp = np.where(has_cif, cif_part, -1) if has_cif is not None else \
        np.full(len(df), -1, dtype=np.int32)
    by_part = {}
    for row_id in range(len(df)):
        by_part.setdefault(int(grp[row_id]), []).append(row_id)
    log.info("escrita: %d linhas, %d partes de origem, %d sem CIF",
             len(df), len([k for k in by_part if k >= 0]), len(by_part.get(-1, [])))

    # Limpa o layout anterior no Hub: os shards de uma execucao passada e o
    # canonical.parquet unico. Sem isso o viewer do Hub ve dois conjuntos e os
    # shards antigos se misturam aos novos.
    try:
        from huggingface_hub import CommitOperationDelete
        existing = api.list_repo_files(repo_id=repo, repo_type="dataset")
        old = [f for f in existing
               if f == "canonical.parquet" or f.startswith("canonical/")]
        if old:
            del_ops = [CommitOperationDelete(path_in_repo=f) for f in old]
            api.create_commit(repo_id=repo, repo_type="dataset",
                              operations=del_ops,
                              commit_message="merge canonico: remove layout antigo"
                                             " (%d arquivos)" % len(old))
            log.info("removidos %d arquivos do layout antigo", len(old))
    except Exception as e:
        log.warning("limpeza do layout antigo falhou: %s", str(e)[:120])

    n_shards = 0
    cif_filled = 0
    # Orcamento por shard: o Hub limita a 256 commits/hora por repo e uma parte
    # por shard passaria disso (sao 692 partes). Os shards sao cheios ate
    # SHARD_BYTES de CIF, entao sao ~20 commits no total.
    buf_rows = []      # linhas (row_id)
    buf_cifs = []      # CIF correspondente
    buf_bytes = 0
    buf_part = -1

    def _emit(part_i, row_ids, cifs):
        """Grava um arquivo por split e commita ao Hub.

        O split e uma COLUNA do canonical, mas o load_dataset so enxerga
        splits de verdade se cada um tiver o seu arquivo. O buffer mistura
        splits (o corte e por bytes de CIF), entao ele e repartido em
        canonical/<split>/part-NNNN.parquet.
        """
        nonlocal n_shards
        by_split = {}
        for r, c in zip(row_ids, cifs):
            by_split.setdefault(str(df.at[r, "split"]), []).append((r, c))
        # Um commit por buffer com os arquivos dos tres splits: um commit por
        # split triplicaria a contagem e o Hub limita a 256 commits/hora.
        ops = []
        for sp in sorted(by_split):
            pairs = by_split[sp]
            ids = [p[0] for p in pairs]
            cs = [p[1] for p in pairs]
            sub = df.iloc[ids].copy()
            sub["structure_cif"] = cs
            path = shards / ("canonical-%s-%04d.parquet" % (sp, n_shards))
            # Row group por BYTES de CIF, nao por linhas: o viewer do Hub recusa
            # acima de 300 MB descomprimidos e o CIF do COD tem mediana de 33 KB
            # (210 KB/linha de media) — 20 mil linhas dariam ~4 GB.
            writer = None
            start, acc = 0, 0
            for k, c in enumerate(cs):
                acc += len(c)
                if acc >= CIF_ROW_BUDGET or k == len(cs) - 1:
                    blk = sub.iloc[start:k + 1]
                    tbl = pa.Table.from_pandas(blk, preserve_index=False)
                    if writer is None:
                        writer = pqw.ParquetWriter(path, tbl.schema,
                                                   compression="zstd",
                                                   compression_level=ZSTD_LEVEL)
                    writer.write(tbl)
                    del blk, tbl
                    pa.default_memory_pool().release_unused()
                    start, acc = k + 1, 0
            if writer is not None:
                writer.close()
            nbytes = path.stat().st_size
            ops.append(CommitOperationAdd(
                path_in_repo="canonical/%s/part-%04d.parquet" % (sp, n_shards),
                path_or_fileobj=str(path)))
            n_shards += 1
            log.info("shard %d (%s): linhas=%d bytes=%d mem=%.1fGB %.0fs",
                     n_shards, sp, len(ids), nbytes, _rss_gb(),
                     time.monotonic() - t0)
        if ops:
            api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                              commit_message="canonical shards %d: %d linhas"
                                             % (n_shards, len(row_ids)))
            for op in ops:
                Path(op.path_or_fileobj).unlink(missing_ok=True)

    def _add(part_i, row_ids, cifs):
        """Acumula no shard corrente; fecha quando o orcamento estoura.

        O shard agrupa linhas de varias partes de origem (o corte e por bytes
        de CIF): um shard por parte daria 692 commits, acima do limite de 256
        commits/hora do Hub.
        """
        nonlocal buf_bytes, buf_part
        buf_rows.extend(row_ids)
        buf_cifs.extend(cifs)
        buf_bytes += sum(len(c) for c in cifs)
        if buf_bytes >= SHARD_BYTES:
            _emit(part_i, buf_rows, buf_cifs)
            buf_rows.clear(); buf_cifs.clear(); buf_bytes = 0

    # Formulas sem CIF primeiro (nao dependem de ler parte nenhuma).
    if -1 in by_part:
        ids = by_part.pop(-1)
        _add(-1, ids, [""] * len(ids))

    for i, remote in enumerate(part_files):
        row_ids = by_part.get(i)
        if not row_ids:
            continue
        want = {}
        for r in row_ids:
            want[str(df.at[r, "formula_reduced"])] = r
        got = {}
        with opener(remote) as fh:
            pf = pq.ParquetFile(fh)
            for d in pf.iter_batches(batch_size=CIF_BATCH_ROWS,
                                     columns=["formula_reduced",
                                              "structure_cif"]):
                for f, c in zip(d.column(0).to_pylist(),
                                d.column(1).to_pylist()):
                    r = want.get(str(f))
                    if r is not None and c and r not in got:
                        got[r] = c
                del d
                pa.default_memory_pool().release_unused()
        cifs = [got.get(r, "") for r in row_ids]
        cif_filled += sum(1 for c in cifs if c)
        _add(i, row_ids, cifs)
        del got, want, cifs
        pa.default_memory_pool().release_unused()
        gc.collect()
        if (i + 1) % 25 == 0:
            log.info("escrita parte %d/%d cif=%d shards=%d mem=%.1fGB %.0fs",
                     i + 1, n_parts, cif_filled, n_shards, _rss_gb(),
                     time.monotonic() - t0)

    if buf_rows:
        _emit(-1, buf_rows, buf_cifs)

    log.info("shards=%d cif=%d em %.0fs", n_shards, cif_filled,
             time.monotonic() - t0)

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
    # Os shards ja foram commitados um a um em canonical/. Aqui vao so os
    # arquivos de prova (audit, sample, README), num commit unico.
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
           for f in [out / "audit.json", out / "sample.jsonl",
                     out / "README.md"]]
    HfApi().create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message="merge canonico: " + str(len(df))
                                         + " linhas em " + str(n_shards)
                                         + " shards")
    log.info("publicado em %.0fs total", time.monotonic() - t0)
    return audit


def render_readme(audit):
    # O frontmatter YAML declara que o dataset e o canonical.parquet. Sem ele o
    # dataset viewer do Hub varre TODOS os parquet do repo — inclusive as 591
    # partes de parts/ — e reporta 13,4 M linhas em vez de 3,7 M.
    # Um split por diretorio: o load_dataset so cria splits de verdade quando
    # cada um tem o seu arquivo. A coluna `split` continua no dado (e o que o
    # treino filtra), mas agora `ds["test"]` tambem existe.
    L = ["---",
         "configs:",
         "- config_name: default",
         "  data_files:",
         "  - split: train",
         "    path: canonical/train/*.parquet",
         "  - split: val",
         "    path: canonical/val/*.parquet",
         "  - split: test",
         "    path: canonical/test/*.parquet",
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
