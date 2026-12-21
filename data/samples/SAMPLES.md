# Amostras dos datasets — o que cada um traz e o que fazer com cada campo

Coletado em 2026-12-21 por `scripts/fetch_samples.py` (+ `fix_samples*.py`).
Cada amostra tem 50 linhas em `data/samples/<nome>.csv`, o cabeçalho cru em
`<nome>.head.txt` e o esquema em `<nome>.json`.

## 1. Inventário

| Amostra | Linhas totais | Colunas | O que é |
|---|---|---|---|
| `supercon_mdr_oandm` | ~? (arquivo 19,9 MB) | 191 | SuperCon MDR 2024-03-22, óxido+metal, TSV |
| `3dsc_mp` | 5.759 | 92 | SuperCon casado com estruturas do MP (CIF + Tc + classe) |
| `3dsc_icsd_ids` | 9.150 | 4 | SuperCon casado com ICSD (só Tc + ID ICSD) |
| `foundry_superconductivity` | 16.414 | 2 | SuperCon limpo (Stanev): fórmula + Tc |
| `uci_train` | 21.263 | 82 | Hamidieh: 81 descritores de composição + Tc |
| `uci_unique_m` | 21.263 | 88 | fração elementar (one-hot) das mesmas 21.263 |
| `alexandria` | 5.068.744 | 8 | estrutura (pymatgen JSON) + energia + hull + gap + mag |
| `oqmd_index` | ~1,3 M | 3 | só ids (entry/calculation/structure) — dados no HDF5 |
| `jarvis_mp_84k_co` | 84 mil | 42 | estrutura + energia + gap + forças + tensão (ColabFit) |
| `matbench_phonons` | 1.265 | 9 | estrutura + frequência do último fônon óptico (y) |
| `aflow_debye` | 4.896 | 2 | fórmula + temperatura de Debye |
| `osc_candidates` | ~? | 18 | candidatos 2D (C2DB) com t, U, gap, hull, família |
| `osc_active_challenge` | ~? | 20 | subconjunto do desafio com t, U, U/t, A_dwave |

## 2. Achados por dataset

### SuperCon (MDR, 191 colunas)
- **A primeira linha de dados é uma linha de códigos** (`num, refno, commt,
  name, element, ma1, ...`) — tem de ser descartada; o cabeçalho real é a
  linha 0.
- Colunas úteis: `chemical formula`, `common formula of materials`,
  `publication year of reference`, `Tc (of this sample) recommended`,
  `transition temperature (R = 0)`, `transition temperature (mid point)`,
  `lowest temperature for measurement (not superconducting)`,
  `maximum pressure applied`, `space group`, `international table number`,
  `Debye temperature`, `tc measurement method`.
- **Preenchimento na amostra**: fórmula 100%, Tc recomendado 92%, Tc(R=0) 66%,
  Tc(mid) 66%, ano 100%; **pressão máxima 2%, grupo espacial 2%, Debye 2%,
  método de medição 2%, "lowest temperature" 2%**.
- Ou seja: o SuperCon bruto é rico em **Tc e fórmula**, pobre em estrutura,
  pressão e Debye. As colunas de Hc1/Hc2/gap/Meissner são **consequências da
  supercondução** → proibidas na entrada (README §2).
- Há colunas duplicadas por sufixo (`element name of materials.1`, ...) e
  unidades em colunas separadas (`unit of Tc`, `unit of ...`).

### 3DSC_MP (92 colunas)
- Traz `formula_sc`, `tc`, `sc_class` (Other/Heavy_fermion/Chevrel/Oxide/...),
  `synth_doped` (True/False), `cif` (CIF da estrutura), `cif_before_synthetic_doping`,
  `spacegroup_2`, `crystal_system_2`, `lata_2/latb_2/latc_2`, `band_gap_2`,
  `dos_2`, `e_above_hull_2`, `formation_energy_per_atom_2`,
  `total_magnetization_2`, `icsd_ids_2`, `material_id_2`, `weight`.
- `Reason for exclusion` está vazio na amostra (é coluna de auditoria).
- `synth_doped` marca estrutura dopada sinteticamente — **importante**: 26/50
  da amostra são `True`; o CIF pode ser uma estrutura "antes do doping"
  (`cif_before_synthetic_doping`). Decidir qual usar.
- `formula_similarity`, `totreldiff`, `formula_frac`,
  `correct_formula_frac` são **metadados do casamento** SuperCon↔MP, não
  features físicas.
- `sc_class` é a família (útil para o split estratificado do §5.3).

### 3DSC_ICSD (4 colunas)
- Só `formula_sc`, `tc`, `database_id_2` (ICSD-xxxxxx), `synth_doped`.
- **Sem estrutura** — o CIF teria de vir do ICSD (comercial). Serve para
  contagem/validação, não para a torre 1.

### foundry_superconductivity (16.414)
- `name` (fórmula) + `Tc`. É o SuperCon limpo do Stanev — bom para checar
  duplicatas e para o baseline só-composição.

### UCI (Hamidieh)
- 81 descritores **de composição** (massa atômica, raio, eletronegatividade,
  entropia, valência...) + `critical_temp`.
- **É composição pura** → serve só como baseline/controle, nunca como entrada
  da torre de física (README §2).

### Alexandria (5,07 M)
- `material_id`, `formula`, `energy`, `e_above_hull`, `band_gap`,
  `total_mag`, `n_sites`, `structure` (JSON pymatgen).
- Sem fônons, sem λ, sem Tc. É a maior fonte de estrutura + energia.

### OQMD (índice)
- `entry_id`, `calculation_id`, `structure_id` — os dados ficam no
  `all.hdf5` (561 MB) / `oqmd.tar.gz` (65 MB). O índice sozinho não serve.

### JARVIS (ColabFit, 84 mil)
- 42 colunas: `energy`, `atomic_forces`, `cauchy_stress`,
  `electronic_band_gap`, `formation_energy`, `energy_above_hull`,
  `chemical_formula_hill/reduced/anonymous`, `elements`, `elements_ratios`,
  `cell`, `positions`, `nsites`, `nelements`, `pbc`.
- **Atenção**: o schema varia entre arquivos (`software` é VARCHAR num e
  VARCHAR[] noutro) — ler com `union_by_name=true` ou arquivo por arquivo.
- `chemical_formula_*` e `elements_ratios` são composição → fora da torre 2.

### Matbench phonons (1.265)
- `positions`, `atomic_numbers`, `cell`, `pbc`, `natoms`, `tags`, `fixed`,
  `y` (frequência do último fônon óptico, cm⁻¹).
- Estrutura + um alvo de fônon. Bom para pré-treino da torre 1.

### AFLOW Debye (4.896)
- `formula` + `target` (temperatura de Debye, K). Só isso.

### OSC (2D, C2DB)
- `osc_candidates`: `formula`, `family`, `magnetic`, `is_metal`, `gap_pbe`,
  `e_hull`, `layer_group`, `weight_class`, `sc_relevance`, `source`.
- `osc_active_challenge`: `t_ev`, `U_ev`, `U_over_t`, `ef_scf_ev`,
  `n_band`, `delta_hole`, `solver_delta`, `nef`, `A_dwave`, `runtime_s`.
- É um modelo efetivo de Hubbard para 2D — **não** é o mesmo espaço de
  features do bulk. Serve como fonte separada (d-wave), não misturar com o
  dataset principal sem uma coluna `source`.

## 3. Decisões propostas (excluir / reprocessar / unificar)

### Excluir da entrada (vazamento ou proibido)
- SuperCon: `volume fraction of Meissner effect`, `Hc1*`, `Hc2*`,
  `normarized energy gap`, `specific heat jump at Tc`, `-slope in Hc2 vs T`,
  `method of ... derivation` — consequências da supercondução.
- Qualquer `chemical_formula_*`, `elements_ratios`, `formula`,
  `chemical_composition_*`, `norm_formula_*` da torre de física.
- Metadados de casamento do 3DSC (`formula_similarity`, `totreldiff`,
  `formula_frac`, `correct_formula_frac`, `weight`).
- Colunas de unidade separadas (`unit of ...`) — normalizar e descartar.

### Reprocessar
- SuperCon: descartar a linha de códigos; escolher **uma** coluna de Tc
  (`Tc (of this sample) recommended`, com fallback para `Tc (R = 0)` e
  `Tc (mid point)`); converter `lowest temperature for measurement` em
  `Tc_censoring_L`; `maximum pressure applied` → `pressure_GPa`;
  `publication year` → feature de época (cuidado: pode virar atalho).
- 3DSC_MP: escolher `cif` ou `cif_before_synthetic_doping` conforme
  `synth_doped`; `sc_class` → `family`; `tc` → `Tc_K`.
- Alexandria/JARVIS: `structure` JSON → CIF/ASE; `e_above_hull` → `e_above_hull`.
- JARVIS: ler com `union_by_name=true`; `elements_ratios` fora da torre 2.
- UCI: só baseline (composição pura).
- OSC: manter em tabela separada com `source='osc_2d'`.

### Unificar (esquema canônico, DATASETS.md §5.4)
```
material_id, source, source_version, source_hash, formula_reduced,
spacegroup, structure_cif, family, label_state, Tc_K, Tc_std,
n_measurements, Tc_censoring_L, pressure_GPa, pressure_state,
DOS_EF, lambda, omega_log, debye_T, e_above_hull, band_gap,
missingness_mask, quality_tier, n_structures, split, family_holdout
```
- `label_state`: superconductor / unidentified / confirmed_non_sc.
- `pressure_state`: ambient / measured / absent.
- `family`: do `sc_class` do 3DSC quando houver; senão regra por estrutura.
- `missingness_mask`: um bit por propriedade (ausente ≠ mascarado).

## 4. O que ainda falta baixar
- SuperCon: arquivo completo (19,9 MB) — a amostra é só o começo.
- 3DSC_MP: o tar.gz tem os CIFs (4,5 MB) — a amostra só trouxe o CSV.
- OQMD: `all.hdf5` (561 MB) ou `oqmd.tar.gz` (65 MB) para as propriedades.
- MP: `materials-project.tar.gz` (38,7 MB) + `all.hdf5` (215 MB).
- Alexandria: 30 parquets (~5 M linhas).
- JARVIS: 84 mil configurações (parquets por elemento).

## Fontes

- SuperCon (NIMS) — https://doi.org/10.48505/nims.3739
- 3DSC_MP / 3DSC_ICSD — https://doi.org/10.6084/m9.figshare.c.6914407.v1
- Foundry/Stanev — https://doi.org/10.1038/s41524-018-0085-8
- UCI (Hamidieh) — https://doi.org/10.24432/C53P47 ;
  https://archive.ics.uci.edu/ml/datasets/Superconductivty+Data
- Alexandria — https://alexandria.icams.rub.de
- OQMD — https://oqmd.org/download
- JARVIS-DFT 3D — https://doi.org/10.6084/m9.figshare.6815699.v11
- Matbench phonons — https://matbench.materialsproject.org
- AFLOW Debye — https://aflow.org
- OSC / C2DB — https://cmr.fysik.dtu.dk/c2db/c2db.html
- Coleta: `scripts/fetch_samples.py` (+ `fix_samples*.py`)
