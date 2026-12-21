# Delta-SuperCon - dataset canonico

Gerado por scripts/build_dataset.py em 2026-12-21T12:10:58+00:00.

## Fontes

| fonte | versao | linhas | sha256 |
|---|---|---|---|
| supercon_mdr | 2024-03-22 | 33458 | f599ef0040c18521 |
| 3dsc_mp | 2023-06 | 5773 | df2575280064e9c4 |
| foundry_superconductivity | stanev-2018 | 16414 | df0f1654683afe4a |
| aflow_debye | aflow-2024 | join | a9c47aa4e146b0ea |
| mp_summary_sample | api-sample-2000 | join | acb93f0737b242ff |
| alexandria_shard0 | sAlex-shard0 | join | 16e046bae07174a6 |
| jarvis_dft | jdft_3d-9-24-2025 | join | 9dacb55ac8371c7c |

## Contagens

- linhas: 18470
- materiais unicos: 18470
- Tc disponivel: 15905

### familia

- other: 7482
- cuprate: 6744
- ferrite: 1778
- heavy_fermion: 1163
- oxide: 729
- carbon: 305
- chevrel: 269

### label_state

- superconductor: 14069
- unidentified: 2906
- confirmed_non_sc: 1495

### split

- train: 13847
- test: 2893
- val: 1730

## Taxa de ausencia por propriedade

| propriedade | ausente |
|---|---|
| DOS_EF | 100.0% |
| lambda | 100.0% |
| omega_log | 100.0% |
| debye_T | 95.2% |
| e_above_hull | 67.2% |
| band_gap | 67.2% |
| formation_energy | 88.4% |
| bulk_modulus | 95.4% |
| shear_modulus | 95.4% |
| eps_static | 92.1% |
| magmom | 88.7% |
| phonon_freq | 100.0% |
| spacegroup | 59.3% |
| structure_cif | 68.8% |

## Gate

{
  "formula_duplicada": {
    "value": 0,
    "ok": true
  },
  "material_em_dois_splits": {
    "value": 0,
    "ok": true
  },
  "familia_holdout_no_treino": {
    "value": [],
    "ok": true
  },
  "colunas_de_vazamento": {
    "value": [],
    "ok": true
  },
  "tc_por_split": {
    "test": {
      "count": 2453,
      "mean": 15.254,
      "median": 3.7,
      "std": 25.244
    },
    "train": {
      "count": 11940,
      "mean": 23.75,
      "median": 9.538,
      "std": 29.806
    },
    "val": {
      "count": 1512,
      "mean": 25.235,
      "median": 9.075,
      "std": 31.886
    }
  },
  "baseline_composicao_mae": {
    "value": 16.686,
    "n_test": 2453
  },
  "baseline_allen_dynes": {
    "value": "nao calculavel",
    "reason": "lambda e omega_log ausentes em 100% das linhas (nenhuma fonte aberta em escala)"
  }
}

## Notas

- lambda, omega_log, DOS_EF e phonon_freq nao tem fonte aberta em escala:
  ficam ausentes e o bit correspondente do missingness_mask e 0.
- Tc_supercon do JARVIS-DFT e rotulo calculado, nao experimental: nao entra como rotulo.
- structure_cif fica no Parquet; o JSONL referencia structure_path.
