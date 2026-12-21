# Dados brutos baixados (data/raw)

Baixado em 2026-12-21 por `scripts/fetch_raw.py` (15 arquivos, 747 MB, 0 falhas).
Log estruturado em `logs/fetch_raw-<ts>.jsonl`; sha256 e tamanho de cada arquivo
em `data/raw/MANIFEST.json`.

## 1. Inventário

| Arquivo | Tamanho | Linhas | Cols | Observação |
|---|---|---|---|---|
| `supercon/20240322_MDR_OAndM.txt` | 19 MB | 33.458 | 191 | SuperCon MDR 2024-03-22 (óxido+metal), TSV |
| `supercon/240322_MDR_Organic.txt` | 4 KB | — | — | **só metadado YAML**, não tem dados |
| `supercon/data.zip` | 3 MB | 5.772 arquivos | — | dados de figuras (`dat/*.csv`), não é o dataset |
| `3dsc/3DSC_MP.tar.gz` | 4,4 MB | 5.773 | 92 | CSV + 21.808 CIFs |
| `3dsc/3DSC_ICSD_only_IDs.csv` | 3,3 MB | 9.150 | 4 | só fórmula, Tc, ID ICSD, synth_doped |
| `hf/foundry_superconductivity.parquet` | 312 KB | 16.414 | 2 | SuperCon limpo (Stanev) |
| `hf/alexandria_shard0.parquet` | 132 MB | 168.959 | 8 | 1 de 30 shards (5,07 M no total) |
| `hf/jarvis_co_0.parquet` | 436 MB | 83.421 | 42 | ColabFit JARVIS (só Co) |
| `hf/mp_toolkits.tar.gz` | 37 MB | 133.420 | 11 | HDF5: cell, energy_above_hull, energy_pa, material_id, pos, z |
| `hf/oqmd_toolkits.tar.gz` | 63 MB | 1.021.320 | 11 | HDF5: cell, energy_above_hull, energy_pa, entry_id, pos, z |
| `hf/oqmd_all_index.parquet` | 18 MB | 1.407.269 | 3 | entry_id, calculation_id, structure_id |
| `hf/matbench_phonons_train.parquet` | 156 KB | 910 | 9 | estrutura + y (frequência) |
| `hf/matbench_phonons_test.parquet` | 44 KB | 253 | 9 | idem |
| `hf/aflow_debye.parquet` | 80 KB | 4.896 | 2 | fórmula + Debye |
| `hf/osc_active_challenge.csv` | 256 KB | — | 20 | 2D: t, U, U/t, A_dwave |
| `hf/osc_candidates.csv` | 984 KB | — | 18 | 2D: gap, hull, família |

## 2. Achados que mudam o processamento

### SuperCon (33.458 linhas)
- **A linha 1 é uma linha de códigos** (`num, refno, commt, name, element, ma1…`)
  → `skiprows=[1]` ao ler.
- Preenchimento: fórmula 100%, **Tc recomendado 78,8%**, Tc(R=0) 12,1%,
  Tc(mid) 12,1%, "lowest temperature" 13,9%, **pressão máxima 0,05%**,
  grupo espacial 11,1%, Debye 5,5%, ano 99,5%.
- Tc vai de **0 a 323 K** — há Tc = 0 (censura, não zero).
- **O conjunto orgânico não está publicado como dado** no MDR (só YAML de
  metadados). O SuperCon disponível é só óxido+metal.

### 3DSC_MP (5.773 linhas, 92 cols)
- `sc_class`: Other 3.529, Cuprate 874, Ferrite 517, Heavy_fermion 418,
  Oxide 320, Chevrel 74, Carbon 30, **Heavy_fermionChevrel 7,
  OxideHeavy_fermion 4** (classes mistas — decidir como tratar).
- `synth_doped`: True 3.437 / False 2.336 (59% dopado sinteticamente).
- `tc` 0–132,9 K, sem nulos.
- O tar tem **21.808 CIFs** (um por estrutura) — a torre 1 sai daqui.

### Alexandria (shard 0 de 30)
- 168.959 linhas; 5,07 M no total.
- `e_above_hull <= 0`: 2.831 (1,7%); `band_gap > 0`: 73.889 (44%).
- **19.337 fórmulas duplicadas (11,4%)** — o dedupe por estrutura é obrigatório
  mesmo dentro de um shard.

### JARVIS (ColabFit, shard Co)
- 83.421 linhas, 42 cols.
- **`energy`, `electronic_band_gap` e `energy_above_hull` estão 100% nulos**
  neste shard; só `formation_energy` está preenchido. O ColabFit guarda os
  valores em `property_metadata_path` (JSON por propriedade) — ou seja, este
  parquet **não serve** para gap/hull; para isso é preciso o JARVIS-DFT original.
- 26.995 fórmulas duplicadas (32%).

### MP e OQMD (toolkits HDF5)
- MP: 133.420 estruturas; campos `cell`, `energy_above_hull`, `energy_pa`,
  `material_id`, `num_atoms`, `pos`, `z`, `periodic`. **Sem band gap, sem DOS.**
- OQMD: 1.021.320 estruturas; mesmos campos com `entry_id`.
- O índice do OQMD tem 1.407.269 entradas (mais que as 1.021.320 do HDF5).

### Matbench phonons
- train 910 + test 253 = 1.163 (o total do Matbench é 1.265; faltam 102).

### OSC (2D)
- `active_challenge`: 20 cols (t_ev, U_ev, U_over_t, ef_scf_ev, n_band,
  delta_hole, solver_delta, nef, A_dwave, runtime_s, ph_mapped).
- `candidates`: 18 cols (gap_pbe, e_hull, layer_group, family, magnetic,
  is_metal, sc_relevance, source).

## 2.1 JARVIS-DFT 3D (baixado em 2026-12-21)

Fonte: Figshare do NIST, `JARVIS-DFT 3D dataset (jdft_3d.json)`,
doi 10.6084/m9.figshare.6815699.v11 — arquivo `jdft_3d-9-24-2025.json.zip`
(48,4 MB, descompactado 254 MB), em `data/raw/jarvis/`.

- **93.902 materiais, 64 campos** (o ColabFit tinha 83.421 só de Co e com
  gap/hull nulos — este é o original).
- Preenchimento: `optb88vdw_bandgap` 100%, `ehull` 100%,
  `formation_energy_peratom` 100%, `optb88vdw_total_energy` 100%,
  `density` 100%, `spg_number` 100%, `crys` 100%, `nat` 100%,
  `magmom_outcar` 98,2%, `dimensionality` 99,4%, `mbj_bandgap` 23,0%,
  `icsd` 22,2%, `bulk_modulus_kv` 34,5%, `shear_modulus_gv` 34,5%,
  `elastic_tensor` 36,7%, `epsx` 64,3%, `max_ir_mode`/`min_ir_mode` 5,1%,
  `dfpt_piezo_max_dij` 3,6%, `slme` 10,7%, `exfoliation_energy` 0,9%,
  `hse_gap` 0,1%.
- **`Tc_supercon`: 1.058 materiais (1,1%)**, 962 numéricos, Tc de 0 a 33,5 K.
  É uma fonte de rótulo de supercondutividade **calculada** (não experimental).
- 65.395 fórmulas únicas de 93.902 (30% de repetição de fórmula).
- Campos de estrutura: `atoms` (lattice_mat + coords), `spg`, `spg_symbol`,
  `nat`, `crys`, `dimensionality`, `reference` (mp-xxxx), `jid` (JVASP-xxxxx).
- **`Tc_supercon` é o único campo de supercondutividade** — não há λ, ω_log,
  DOS(E_F) nem Debye.

## 2.2 Materials Project (API, amostra de 2026-12-21)

Chave em `MP_API_KEY` (nunca no código). Script `scripts/fetch_mp.py`.
Baixado: `data/raw/mp/summary_sample.jsonl` (2.000 materiais) e
`phonon_sample.jsonl` (200 registros).

- **Total no MP: 154.377 materiais**; `/materials/phonon/` tem **27.846**
  registros.
- Campos do summary (69 no schema): `material_id`, `formula_pretty`,
  `formula_anonymous`, `chemsys`, `elements`, `nelements`, `nsites`,
  `volume`, `density`, `band_gap`, `is_metal`, `is_magnetic`,
  `total_magnetization`, `formation_energy_per_atom`, `energy_per_atom`,
  `energy_above_hull`, `is_stable`, `symmetry` (crystal_system, symbol,
  number, point_group), `phonon_IDs`, `has_props`, `deprecated`.
- **`phonon_IDs` preenchido em 14,95%** da amostra (≈ 23 mil dos 154 mil).
- Amostra: `band_gap > 0` 64%, `is_metal` 36%, `hull <= 0` 9%,
  `deprecated` 0%, fórmula duplicada 28,6%.
- Endpoint `/materials/phonon/`: campos `identifier`, `phonon_method`
  (dfpt), `epsilon_static`, `born`, `thermal_displacement_data`,
  `structure`, `total_dft_energy`, `supercell_matrix`, `primitive_matrix`,
  `code`, `post_process_settings`, `calc_meta`. **Não tem λ, ω_log, DOS(E_F)
  nem Debye** — só constantes dielétricas e cargas de Born.
- **Não existe endpoint de supercondutividade/Tc no MP.**
- Armadilhas da API: (a) sem `_fields` só volta `material_id`; (b) campos
  inexistentes devolvem 400 com a lista; (c) `has_props.phonon` não é
  filtrável; (d) urllib sem User-Agent leva **403** — mandar UA.

## 3. O que isso implica para o processamento no HF

1. **SuperCon**: ler com `skiprows=[1]`; escolher Tc recomendado com fallback
   R=0/mid; `lowest temperature` → `Tc_censoring_L`; pressão quase toda ausente
   (0,05%) → `pressure_state=absent` para ~100%.
2. **3DSC_MP**: usar os CIFs do tar; `sc_class` → `family` (tratar as 2 classes
   mistas); `synth_doped` decide `cif` vs `cif_before_synthetic_doping`.
3. **Alexandria**: dedupe por estrutura (11% de fórmula repetida); 1 shard já
   dá 169 mil estruturas para testar o pipeline.
4. **JARVIS**: não usar o parquet do ColabFit para gap/hull; buscar o
   JARVIS-DFT original se essas propriedades forem necessárias.
5. **MP/OQMD HDF5**: só estrutura + energia + hull; band gap e DOS teriam de
   vir da API do MP.
6. **Faltando**: SuperCon orgânico (não publicado), 102 phonons, 29 shards da
   Alexandria, JARVIS completo, MP/OQMD completos.

## Fontes

- JARVIS-DFT 3D — https://doi.org/10.6084/m9.figshare.6815699.v11
- SuperCon (NIMS) — https://doi.org/10.48505/nims.3739
- 3DSC_MP — https://doi.org/10.6084/m9.figshare.c.6914407.v1
- Materials Project — https://materialsproject.org ; API
  https://api.materialsproject.org
- OQMD — https://oqmd.org/download
- AFLOW — https://aflow.org
- Alexandria — https://alexandria.icams.rub.de
- Foundry/Stanev — https://doi.org/10.1038/s41524-018-0085-8
- Matbench phonons — https://matbench.materialsproject.org
- OSC / C2DB — https://cmr.fysik.dtu.dk/c2db/c2db.html
- Hash e versão de cada arquivo baixado: `data/raw/MANIFEST.json`
