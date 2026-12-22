# Delta-SuperCon

Descoberta de supercondutores por machine learning — e, mais importante,
identificação de **quais propriedades físicas causam** a supercondutividade.

O projeto monta um dataset canônico de materiais (estrutura + propriedades DFT +
rótulos de Tc), treina modelos que **não podem usar a composição química como
atalho** e valida qualquer candidato antes de afirmar que é uma descoberta.

**Estado (2026-12-22):** dataset canônico com **3.723.512 materiais**, 13 fontes,
gate 4/4. Nenhum modelo treinado ainda — o próximo passo é o pré-registro
(`docs/PREREG.md`) e o primeiro treino.

---

## 1. O que o projeto quer responder

Duas perguntas, em ordem de força da evidência:

1. **Que propriedade física explica a supercondutividade?** (λ, ω_log, Debye,
   DOS(E_F), hull, banda, fônons). É a pergunta causal — a mais valiosa e a mais
   difícil.
2. **Que material é supercondutor e com que Tc?** É a pergunta preditiva.

O risco central é o **atalho químico**: um modelo que aprende "cuprato é
supercondutor" e devolve como candidato qualquer primo químico dos positivos.
Por isso a torre de física **não recebe composição** (ver §3) e o controle
só-composição é obrigatório.

---

## 2. O dataset canônico

Vive no Hugging Face: **https://huggingface.co/datasets/Lumazini-Code/delta-supercon**

| arquivo | o que é |
|---|---|
| `canonical.parquet` | o dataset (3.723.512 linhas, 37 colunas, 1,33 GB) |
| `audit.json` | **fonte autoritativa** de contagens, taxas de ausência e gate |
| `sample.jsonl` | 200 linhas de amostra |
| `README.md` | o dataset card (gerado pelo merge) |
| `parts/<fonte>/*.parquet` | as partes por fonte (605 arquivos, 2,8 GB) |

### 2.1 Estado atual (audit.json de 2026-12-22T19:06:09Z)

**3.723.512 linhas · 13 fontes · gate 4/4**

| fonte | linhas | | fonte | linhas |
|---|---:|---|---|---:|
| alexandria | 2.617.296 | | 3dsc_icsd | 3.725 |
| gnome | 520.786 | | 3dsc_mp | 3.496 |
| oqmd_toolkit | 455.100 | | jarvis_dft | 2.344 |
| mp_dump | 108.107 | | supercon_mdr | 2.154 |
| foundry_superconductivity | 6.186 | | aflow | 29 |
| cod | 4.267 | | aflow_debye | 18 |
| | | | mp_toolkit | 4 |

**Famílias:** other 2.176.822 · heavy_fermion 1.188.701 · oxide 278.227 ·
carbon 27.715 · cuprate 24.668 · ferrite 9.975 · organic 9.739 · chevrel 7.665

**Rótulos:** unidentified 3.706.451 · superconductor 14.183 · confirmed_non_sc 2.878
**Tc:** 18.077 com valor, média 20,0 K, máximo 294 K
**Splits:** train 2.027.847 · test 1.442.183 · val 253.482
**Tier:** A 3.345.834 · B 365.599 · D 12.061 · C 18

**Preenchimento (taxa de ausência):**

| propriedade | ausência | | propriedade | ausência |
|---|---:|---|---|---:|
| `spacegroup` | 0% | | `magmom` | 20,1% |
| `structure_cif` | 0% | | `eps_static` | 98,8% |
| `formation_energy` | 0,5% | | `bulk_modulus` | 99,3% |
| `e_above_hull` | 0,6% | | `shear_modulus` | 99,3% |
| `band_gap` | 9,9% | | `debye_T` | 99,9% |
| | | | `phonon_freq` | 99,97% |
| | | | `lambda`, `omega_log`, `DOS_EF` | **100%** |

**O buraco do projeto:** `lambda`, `omega_log` e `DOS_EF` estão 100% ausentes —
não existe banco aberto em escala. É o que impede a torre de física de existir
(ver §3).

### 2.2 O que o dedupe faz (e o que ele NÃO faz)

O canonical tem **uma linha por fórmula** (`formula_duplicada = 0` no gate). As
partes somam 9,67 M linhas; a união de fórmulas distintas é exatamente
3.723.512. As linhas absorvidas **não são descartadas**: ficam em `also_in`
(preenchido em 100% das linhas).

O `merge_datasets.py` faz **coalesce por coluna**: para cada fórmula, cada
propriedade vem da fonte de maior prioridade que a tenha. Não é "linha
vencedora" — é a união do que cada fonte sabe, e `prop_sources` diz qual fonte
deu cada valor.

**Consequência prática:** uma fonte com menos linhas no canonical do que nas
partes não está sub-representada. Para "completar" uma fonte, o trabalho é rodar
mais **ingest**, não mexer no merge.

### 2.3 Esquema canônico (37 colunas)

```
material_id, source, source_version, source_hash, formula_reduced,
spacegroup, structure_cif, has_cif, family, is_organic, label_state,
Tc_K, Tc_std, n_measurements, Tc_censoring_L, pressure_GPa, pressure_state,
DOS_EF, lambda, omega_log, debye_T, e_above_hull, band_gap,
missingness_mask, quality_tier, tc_flags, n_structures, split,
family_holdout, also_in, formation_energy, bulk_modulus, shear_modulus,
eps_static, magmom, phonon_freq, prop_sources
```

- `has_cif` (bool) existe para a consolidação decidir sem decodificar o CIF
  (ele é 78% dos bytes de cada parte).
- `is_organic` (bool) = tem C e H na fórmula. A família `organic` vem antes de
  `carbon` e `oxide` no `infer_family`.
- `Tc_censoring_L` é o limite superior para `confirmed_non_sc` (nunca Tc = 0).
- `missingness_mask` é um bitmask das 14 propriedades presentes.

---

## 3. O plano do modelo

Documento completo: `docs/PROJECT.md` (no histórico do git) e
`docs/ARCHITECTURE.md`.

**Two-tower** com marcador condicional de 3 estados (supercondutor / não
identificado / não supercondutor confirmado):

- **Torre 1, estrutura** — grafo do cristal (GNN, CGCNN ou ALIGNN).
- **Torre 2, parâmetros físicos — SEM composição** — DOS(E_F), λ, ω_log, Debye,
  hull, banda, fônons. Nenhum derivado de composição entra aqui; a única
  composição visível está implícita no grafo da torre 1.
- **Proibido na entrada**: qualquer consequência da supercondução (gap
  supercondutor, queda de resistividade, Meissner).

**Decisões já tomadas** (`docs/ARCHITECTURE.md` §8):

1. **Torre de física esparsa — aceita.** Sem λ/ω_log/DOS(E_F), a torre 2 é o
   conjunto DFT esparso {band_gap, e_above_hull, formation_energy, debye_T,
   módulos elásticos, magmom}. O two-tower contrastivo fica fora até existir
   dado de entrada.
2. **Encoder: CGCNN do zero (A) e MACE-MP-0 congelado (C) em paralelo.**
3. **Pré-treino supervisionado multi-tarefa** nos rótulos DFT que existem
   (não SSL — o SSL não paga sem rótulo de física).
4. **Alvo de Tc: log(Tc) com loss censurada** `−log Φ((log L − μ)/σ)`.
5. **Ensemble de 5 modelos** para incerteza epistêmica.
6. **Congelar o split em arquivo** e commitar.
7. **Pesos entre tarefas**: incerteza de Kendall & Gal.

**Decidido: classificação por faixa de Tc NÃO é alvo principal.** A faixa "alta"
(≥ 77 K) é 99,2% cupratos — um baseline trivial "cuprate ⇒ alta" já dá F1 macro
0,435. O classificador aprenderia família, que é o atalho que o projeto existe
para evitar.

**Validação** (`docs/VALIDATION.md`): três tipos de afirmação (material novo /
parâmetro físico / método), cada uma com padrão de prova distinto. Gate de
pré-publicação com checklist estatístico, computacional, experimental, causal e
de reprodutibilidade.

**Pré-registro** (`docs/PREREG.md`): protocolo congelado antes do primeiro
treino — hipóteses H1–H4, métrica primária (MAPE em log(Tc)), critério de
sucesso (IC 95% bootstrap pareado excluindo zero), baselines obrigatórios.

---

## 4. Pipeline de dados

Documento completo: `docs/PIPELINE.md` (1.046 linhas — o registro de tudo que
custou execução).

### 4.1 Fluxo

```
fonte → HF Job (ingest) → parts/<fonte>/*.parquet no Hub → merge_datasets.py → canonical.parquet
```

- **Ingest** — um HF Job por fonte baixa da origem, normaliza para o esquema
  canônico e escreve partes de 20 mil linhas no Hub.
- **Merge** — `scripts/jobs/merge_datasets.py` lê as partes, faz o coalesce por
  coluna, resolve rótulo, família, splits e gate, e publica o canonical.

### 4.2 Scripts

| script | o que faz |
|---|---|
| `scripts/jobs/merge_datasets.py` | consolida as partes no canonical (coalesce por coluna) |
| `scripts/jobs/job_cod.py` | ingere o COD (CIF experimental, CC0) |
| `scripts/jobs/job_omat24.py` | ingere o OMat24 (Meta FAIR, ASE LMDB) |
| `scripts/jobs/job_gnome.py` | ingere o GNoME (bucket GCS) |
| `scripts/jobs/job_mp_dump.py` | ingere o dump do Materials Project (Figshare, zip64) |
| `scripts/jobs/job_alexandria.py` | ingere o Alexandria (30 shards) |
| `scripts/jobs/job_aflow.py` | ingere o AFLOW (API AFLUX) |
| `scripts/jobs/job_ingest.py` | ingere as fontes pequenas (supercon, 3dsc, jarvis, foundry, toolkits) |
| `scripts/data/recover_shard.py` | recupera um membro corrompido do MP dump por índice |
| `scripts/data/build_dataset.py` | pipeline local antigo (substituído pelo merge no Hub) |
| `scripts/tests/net_test.py` | diagnóstico de conectividade de dentro de um Job |

### 4.3 Como rodar um ingest

```bash
# token do HF (vive no Manager da Alpha, nunca no ambiente)
export HF_TOKEN=$(python3 -c "
import sqlite3, json
c = sqlite3.connect('/home/felipe/.local/opt/alpha-ai/Modules/mcp_manager/db/ava_mcp_servers.db')
a = json.loads(c.execute(\"select headers_json from mcp_servers where name='huggingface'\").fetchone()[0])['Authorization']
print(a.split(' ',1)[1])
")

hf jobs uv run scripts/jobs/job_cod.py \
  --flavor cpu-basic --timeout 8h --secrets HF_TOKEN \
  --name cod-shard-0 --detach --shard 0/5
```

Depois que os Jobs terminam, rodar o merge:

```bash
hf jobs uv run scripts/jobs/merge_datasets.py \
  --flavor cpu-upgrade --timeout 8h --secrets HF_TOKEN \
  --name merge-canonical --detach --full
```

### 4.4 Armadilhas que custaram execução

Estão todas em `docs/PIPELINE.md` e `AGENTS.md`. As mais caras:

- **`structure_cif` é 78% dos bytes** de cada parte. Ler a coluna só para saber
  se está vazia custa 96% do tempo de leitura → materializar `has_cif` (bool).
- **Row group grande quebra o dataset viewer do Hub.** O default do pandas
  (1 Mi de linhas) gera row groups de ~1,4 GB e o viewer recusa acima de 300 MB
  → `ROW_GROUP_ROWS = 20000`.
- **Sem frontmatter YAML no card, o viewer varre todos os parquet do repo**
  (inclusive as 605 partes) e reporta 13,4 M linhas em vez de 3,7 M.
- **`snapshot_download` devolve `str`, não `Path`.**
- **Um membro corrompido não pode derrubar o Job** — capturar por item e seguir
  (o shard 88 e o 115 do MP dump têm CRC de gzip quebrado na origem).
- **`zstd` nível 1** é o ponto: 43% menor que snappy no mesmo tempo.
- **Não vetorizar a agregação por fórmula** — `groupby` foi 12× mais lento que o
  loop Python; DuckDB foi mais lento e mais faminto de RAM.
- **O servidor do AFLOW recusa os IPs dos HF Jobs** (e o IP residencial também).
- **O COD derruba conexão sob rajada** — retry com backoff resolve.
- **Ao rodar N Jobs com `--shard` em paralelo, o nome da parte precisa incluir o
  shard** — todos começam em `win=0` e escreveriam no mesmo arquivo.

---

## 5. Fontes de dados

Levantamento completo: `docs/DATASETS.md`.

### 5.1 No canonical (13 fontes)

| fonte | o que é | licença |
|---|---|---|
| **Alexandria** | 5,8 M estruturas DFT (sAlex) | aberta |
| **GNoME** (DeepMind) | 2,2 M estruturas, 380 mil estáveis | aberta |
| **OQMD** | 1,3 M+ materiais, GGA-PBE | aberta |
| **Materials Project** | 154.719 estruturas (v2022.10.28) | aberta (API com chave) |
| **Foundry/Stanev** | SuperCon limpo (16.414) | aberta |
| **COD** | 535.110 CIFs **experimentais** | **CC0** |
| **3DSC_ICSD / 3DSC_MP** | SuperCon + estrutura (9.150 / 5.759) | aberta |
| **JARVIS-DFT** | ~75–76 mil materiais (NIST) | aberta |
| **SuperCon MDR** | ~16.400 supercondutores experimentais | aberta |
| **AFLOW** | >3 M compostos (bloqueado por IP) | aberta |
| **OMat24** (Meta FAIR) | 110 M+ cálculos DFT para MLIP | CC-BY-4.0 |
| **Matbench phonons** | 1.265 estruturas + frequência | aberta |

### 5.2 Não processados

- **ICSD** — ~300 mil estruturas experimentais, **licença comercial** (bloqueio
  legal, não técnico).
- **Matbench** — 12 das 13 tarefas.
- **Matbench Discovery / WBM** — 256.963 estruturas de teste.
- **MP Phonon Database v1.1** — 26.413 compostos, 85 GB, Zenodo 20196565.
- **PhononDB**, **Phonix** (~20 mil).
- **UCI Superconductivity** (Hamidieh, 21.263) — só baseline de composição.
- **Zhang et al.** (5.713), **OSC-Superconductor** (2D).
- **λ e ω_log** — não existe banco aberto em escala. É cálculo DFPT, não ingestão.

### 5.3 Por que os orgânicos ficam

O canonical tem 9.739 orgânicos (C+H) e **23 deles são supercondutores com Tc**:
fulleretos dopados (K₃C₆₀, Rb₂NaC₆₀) e grafite intercalado (CaC₆, KC₈), com Tc
de 10 a 30 K. Descartar orgânicos deixaria o modelo sem ver justamente os
supercondutores de Tc mais alta fora dos cupratos.

---

## 6. Documentos

| documento | o que tem |
|---|---|
| `AGENTS.md` | regras de trabalho, logging obrigatório, como rodar ingestão em escala, armadilhas |
| `docs/DATASETS.md` | levantamento das fontes, estado de ingestão, regras de curadoria |
| `docs/PIPELINE.md` | o que o pipeline faz, armadilhas, medições de performance, métodos não escritos |
| `docs/ARCHITECTURE.md` | estudo de arquitetura: o que os dados permitem, arquiteturas candidatas, decisões |
| `docs/PREREG.md` | pré-registro do experimento de arquitetura (congelado) |
| `docs/VALIDATION.md` | validação de uma descoberta antes de publicar (checklist) |
| `data/raw/RAW.md` | inventário dos dados brutos baixados e achados que mudam o processamento |
| `data/samples/SAMPLES.md` | amostras dos datasets: o que cada campo traz |

---

## 7. Ordem de execução (o que falta)

1. **Dados** — ✅ feito (3,7 M materiais, 13 fontes, gate 4/4). O COD completo
   está em ingest (5 shards rodando).
2. **Baseline tabular** (escalares físicos + GBM) e **Allen–Dynes** com
   μ* = 0,10/0,13 — o piso numérico que qualquer rede tem de bater.
3. **Baseline só-composição** (fração elementar) — o controle que a torre de
   física precisa superar.
4. **Torre 2 sozinha** (MLP sobre os escalares, sem composição).
5. **Torre 1 + alinhamento contrastivo** e depois o two-tower completo.
6. **Fase 2** (congelar torres, cabeça de Tc/pressão, depois descongelar).
7. **Análise de espaço latente e candidatos** com validação em DFT.

Treino no **Kaggle** (notebooks com GPU/TPU); inferência local e, se a máquina
não suportar, no **Google Colab** via Playwright (manual).

---

## 8. Fontes

- **Dataset canônico** — https://huggingface.co/datasets/Lumazini-Code/delta-supercon
- **Repositório** — https://github.com/Lumazini-Code/Delta-Supercon
- SuperCon (NIMS) — https://doi.org/10.48505/nims.3739
- 3DSC — Sommer, Willa, Schmalian et al., Sci. Data 10, 816 (2023) —
  https://doi.org/10.1038/s41597-023-02721-y
- JARVIS-DFT 3D — https://doi.org/10.6084/m9.figshare.6815699.v11
- Materials Project — https://materialsproject.org
- OQMD — https://oqmd.org/download
- AFLOW — https://aflow.org
- Alexandria — https://alexandria.icams.rub.de
- Foundry/Stanev — Stanev et al., npj Comput. Mater. 4, 29 (2018) —
  https://doi.org/10.1038/s41524-018-0085-8
- COD — https://www.crystallography.net/cod/ (CC0)
- OMat24 — Barroso-Luque et al., arXiv 2410.12771 —
  https://huggingface.co/datasets/facebook/OMAT24
- GNoME — Merchant et al., Nature 624, 80–85 (2023)
- Matbench — https://matbench.materialsproject.org
- Matbench Discovery — Riebesell et al., Nature Machine Intelligence 7, 836–847
  (2025) — https://matbench-discovery.materialsproject.org
- MP Phonon Database v1.1 — Zenodo registro 20196565
- Géron, *Hands-On Machine Learning* — cap. 2, 3, 11, 15 (livro do catálogo)
- Russell & Norvig, *AIMA* — 13.5, 16.6, 19.4, 21.5 (livro do catálogo)
- Xie & Grossman, CGCNN, Phys. Rev. Lett. 120, 145301 (2018) —
  https://arxiv.org/abs/1710.10324
- Choudhary & DeCost, ALIGNN, npj Comput. Mater. 7, 185 (2021)
- SPMat, Commun. Mater. (2025) — https://arxiv.org/abs/2504.20112
- AuditMatML (controle de FDR) — https://arxiv.org/abs/2612.20220
- Pré-registro / registered reports — FORS Guide 09,
  https://doi.org/10.24449/FG-2020-00009
