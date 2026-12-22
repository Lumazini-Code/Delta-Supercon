# Delta-SuperCon — levantamento de datasets

Levantamento feito em 2026-12-21. Números conferidos nas fontes citadas; onde a
fonte não fecha o número, está marcado como "não confirmado".

## 0. Estado de ingestão (2026-12-22)

Três estados possíveis por fonte, e a diferença importa:

- **canonical** — as linhas estão em `canonical.parquet`, contadas no
  `audit.json` do repo `Lumazini-Code/delta-supercon`. É o que o treino vê.
- **digest** — as partes Parquet existem em `parts/<fonte>/` no Hub, mas a
  consolidação ainda não rodou (ou rodou antes de a fonte entrar). Não está no
  canonical.
- **não processado** — nada foi baixado nem convertido.

O `audit.json` é a fonte autoritativa do primeiro estado; a listagem de
`parts/*/*.parquet` é a do segundo.

### 0.1 No canonical (13 fontes, 3.723.512 linhas)

Do `audit.json` gerado em 2026-12-22T19:06:09Z. Gate 4/4.

| Fonte | Linhas no canonical | Partes no Hub | Cobertura |
|---|---:|---:|---|
| Alexandria | 2.617.296 | 270 (1.114,6 MB) | parcial — o levantamento fala em 5,8 M estruturas |
| GNoME | 520.786 | 28 (219,8 MB) | ~381 mil estáveis + o resto do summary |
| OQMD (toolkit) | 455.100 | 52 (149,2 MB) | parcial — o dump completo tem 1,3 M+ |
| MP dump | 108.107 | 147 (496,5 MB) | parcial — 154.719 na v2022.10.28 |
| Foundry/Stanev | 6.186 | 2 (0,8 MB) | ok |
| COD | 4.267 | 1 (273,7 MB) | **amostra** — 5 shards em ingest (514.527 ids) |
| 3DSC_ICSD | 3.725 | 5 (0,3 MB) | ok |
| 3DSC_MP | 3.496 | 2 (1,3 MB) | ok |
| JARVIS-DFT | 2.344 | 6 (47,5 MB) | parcial — a base tem ~75–76 mil |
| SuperCon MDR | 2.154 | 3 (0,9 MB) | ok |
| AFLOW | 29 | 22 (7,2 MB) | **bloqueio por IP** — ver §3.8.1 |
| AFLOW Debye | 18 | (idem) | **na prática vazio** — `debye_T` tem 99,87% de ausência |
| MP toolkit | 4 | 7 (74,1 MB) | **praticamente vazio** |

Total de partes no Hub: 605 arquivos, 2,8 GB.

### 0.2 Digest feito, fora do canonical

| Fonte | Partes no Hub | Situação |
|---|---:|---|
| **OMat24** | 59 (441,4 MB) | 1.171.316 linhas do split de 1M. **0 fórmulas novas** — todas já estão no canonical. |
| **Matbench phonons** | 1 (0,2 MB) | 1.080 fórmulas, **0 novas**. |

### 0.3 Não processados

**Estrutura + DFT (§1):**

- **ICSD** — ~300 mil estruturas, licença comercial (bloqueio legal, não técnico).
- **Matbench** — 12 das 13 tarefas (só `phonons` foi digerido).
- **Matbench Discovery / WBM** — 256.963 estruturas de teste. O sAlex entrou via
  `alexandria`, mas o WBM não.

**Fônons e torre 2 (§2):**

- **MP Phonon Database v1.1** — 26.413 compostos, 85 GB, Zenodo 20196565.
- **PhononDB (Togo)**.
- **Phonix** — ~20 mil compostos.
- **λ e ω_log** — não existe banco aberto em escala; `missing_rate = 1.0` nos
  dois. É o buraco real do plano, não uma fonte esquecida.

**Rótulos e Tc (§3):**

- **UCI Superconductivity (Hamidieh)** — 21.263 supercondutores, só baseline de
  composição (sem estrutura).
- ⬜ **Zhang et al.** — 5.713 entradas SuperCon+ICSD.
- **OSC-Superconductor** (FINAL-Bench) — 1K–10K entradas, materiais 2D.
- **Extras do HF** — `shreyaspullehf/superconductor-3dsc`,
  `shreyaspullehf/superconductor-dataset`, `atom-int-team/materials-project`,
  `colabfit/*` (este último só foi usado para amostragem).

### 0.4 O que fazer, em ordem

1. **Terminar o ingest do COD** — 5 shards rodando (514.527 ids). Depois, rodar
   o merge.
2. **Completar o que está parcial e já tem pipeline**: JARVIS (2.344 de ~75 mil),
   OQMD (455 mil de 1,3 M), Alexandria (2,6 M de 5,8 M), MP dump (108 mil).
   Aqui o gargalo é tempo de Job, não código.
3. **AFLOW** — 29 linhas é ruído. Retomar só quando o bloqueio por IP expirar
   (§3.8.1); o caminho do `positions_fractional` já está validado.
4. **Fônons** — MP Phonon DB é o próximo grande, e é o que destrava a torre 2.
5. **λ e ω_log** — não é ingestão, é cálculo DFPT. Decisão de projeto, não de
   pipeline.

## 1. Estrutura cristalina + propriedades DFT (grandes)

Estado: ✅ canonical · 🟡 digest (partes no Hub, fora do canonical) · ⬜ não processado.

| Dataset | Estado | Tamanho | Conteúdo | Acesso |
|---|---|---|---|---|
| **Materials Project (MP)** | ✅ canonical (108.107; parcial) | 154.719 estruturas na v2022.10.28 (Matbench Discovery); >200 mil entradas hoje | estrutura relaxada, energia de formação, e_above_hull, band gap, DOS, elasticidade, magnetismo | API com chave; dump público no Figshare (14 GB, `all_mp_tasks`) |
| **OQMD** | ✅ canonical (455.100; parcial) | 1,3 milhão+ materiais (v1.7, maio/2025) | GGA-PBE consistente, formação, hull, estrutura | dump MySQL (~100 GB), oqmd.org/download |
| **AFLOW (AFLOWLIB)** | ✅ canonical (29; bloqueio por IP) | >3 milhões de compostos | estrutura, gap, Debye (modelo quase-harmônico), elasticidade | aflow.org, API REST |
| **Alexandria** | ✅ canonical (2.617.296; parcial) | 5,8 milhões de estruturas (expansão 2025; 175 mil no hull); sAlex25 com 14 M fora do equilíbrio (forças/tensões) | estrutura, energia, hull | alexandria.icams.rub.de; sAlex no Matbench Discovery |
| **JARVIS-DFT (NIST)** | ✅ canonical (2.344; parcial) | ~75–76 mil materiais | optb88vdw/TBmBJ, gap, fônons, dielétrico, 2D (JARVIS-2D) | jarvis.nist.gov, API |
| **OMat24 (Meta FAIR)** | 🟡 digest (59 partes; 0 fórmulas novas) | 110 M+ cálculos DFT (101 M de treino, ~3,2 M materiais distintos) | energia, forças, tensão — feito para MLIP | Hugging Face `facebook/OMAT24` (LMDB/ASE) |
| **GNoME (DeepMind)** | ✅ canonical (520.786) | 2,2 M estruturas (380 mil estáveis) | estrutura + energia | dump público (Figshare) |
| **COD** | 🟡 amostra no canonical (4.267); 5 shards em ingest | 535.110 estruturas experimentais | CIF experimental | crystallography.net |
| **ICSD** | ⬜ não processado (licença comercial) | ~300 mil estruturas experimentais (não confirmado) | CIF experimental | comercial (licença) |
| **Matbench** | 🟡 `phonons` digerido (0 fórmulas novas) | 13 tarefas (ex.: phonons 1.265, dielectric 4.764, expt_gap 4.604) | benchmark com splits fixos | matbench.materialsproject.org |
| **Matbench Discovery** | ⬜ WBM não ingerido (sAlex entrou via Alexandria) | MP 154.719 treino + WBM 256.963 teste + sAlex ~10 M | benchmark de descoberta | matbench-discovery.materialsproject.org |

## 2. Fônons e acoplamento elétron-fônon (torre 2)

- ⬜ **Materials Project Phonon Database v1.1** — 26.413 compostos, 85 GB,
  Zenodo (registro 20196565). Fônons, DOS, propriedades térmicas.
- ⬜ **PhononDB (Togo)** — base de fônons de primeira ordem (phonopy);
  phonondb.org agrega OQMD, MP e Alexandria.
- ⬜ **Phonix** — ~20.000 compostos não metálicos/não magnéticos, fônons
  anharmônicos (v2026.03.28.1).
- 🟡 **Temperatura de Debye** — disponível no AFLOW (modelo quase-harmônico de
  Toher et al. 2014). Digerido (`aflow_debye`, 18 linhas no canonical), mas
  `debye_T` tem `missing_rate = 0.9987`: na prática não há dado.
- ⬜ **λ e ω_log**: **não existe banco aberto em escala**. O que há são benchmarks
  pequenos (ex.: `kunyuan/dfpt-lambda-benchmark`, 21 materiais com λ
  experimental vs DFPT) e cálculos DFPT/EPW caso a caso. É o buraco real do
  plano: λ e ω_log teriam de ser calculados (10²–10⁵ core-hours por material)
  ou extraídos de literatura.

## 3. Supercondutividade (rótulos e Tc)

- ✅ **SuperCon (NIMS)** — maior base de supercondutores experimentais; ~16.400
  compostos após a limpeza de Stanev et al. (2018). Disponível no MDR do NIMS
  (doi 10.48505/nims.3739), subconjuntos "óxido/metal" e "orgânico";
  **exclui hidretos de alta pressão**.
- ✅ **3DSC (Sommer et al., Scientific Data 2023)** — SuperCon + estrutura
  cristalina: **3DSC_MP** = 5.759 entradas / 5.773 estruturas; **3DSC_ICSD** =
  9.150 entradas / 86.490 estruturas. Figshare doi 10.6084/m9.figshare.c.6914407.v1;
  código em github.com/aimat-lab/3DSC.
- ⬜ **UCI Superconductivity Data (Hamidieh 2018)** — 21.263 supercondutores com
  81 features + Tc (sem estrutura cristalina).
- ⬜ **Zhang et al.** — 5.713 entradas SuperCon+ICSD.
- ⬜ **OSC-Superconductor** (Hugging Face, FINAL-Bench) — desafio de
  supercondutividade d-wave em materiais 2D, 1K–10K entradas.
- ⬜ Hugging Face: `shreyaspullehf/superconductor-3dsc`,
  `shreyaspullehf/superconductor-dataset`, `atom-int-team/materials-project`,
  `colabfit/*`.

## 4. Leitura para o plano

1. **Estrutura e propriedades escalares (DOS, gap, hull, Debye, fônons) têm de
   sobra** — MP, OQMD, AFLOW, Alexandria, JARVIS, OMat24, GNoME.
2. **O gargalo é λ e ω_log** — não há base aberta em escala. Ou calculamos DFPT
   para um subconjunto (HPC, não Kaggle), ou usamos fônons/Debye como proxy e
   tratamos λ como ausente (reforça o cuidado MNAR do README §2.1).
3. **Supercondutividade rotulada é pequena e enviesada**: SuperCon ~16 mil
   compostos, 3DSC_MP só 5,7 mil com estrutura, e a cobertura de DFT é dominada
   por convencionais.
4. **Duplicatas e proveniência são reais**: MP, OQMD, AFLOW e Alexandria
   compartilham estruturas do ICSD e têm polimorfos; o 3DSC_ICSD tem 86 mil
   estruturas para 9 mil entradas (múltiplas temperaturas de cristal). Dedupe
   por id de material e split por família continuam obrigatórios.

## 5. Curadoria: filtrar, montar, reprocessar e organizar

Pesquisa feita em 2026-12-21 nos dois livros do catálogo (Hands-On ML, cap. 2 e
3; AIMA, cap. 13.5, 19.4, 21.5) e na literatura de ML para materiais (3DSC,
Matbench Discovery, "Intelligent but Unanchored", arXiv 2612.27911).

### 5.1 O problema central: o dataset é um retrato da literatura, não da natureza

- O SuperCon é **muito agrupado** ("very clustered, with many data points coming
  from narrow groups of materials" — 3DSC, Scientific Data 2023). A partição do
  3DSC em 7 classes mostra o desequilíbrio: Others 4.068, Cuprates 3.189,
  Ferrites 936, Heavy fermions 402, Oxides 384, Chevrel 103, Carbon-based 46
  (3DSC_ICSD); no 3DSC_MP: Others 3.525, Cuprates 874, Ferrites 517, Heavy
  fermions 418, Oxides 310, Chevrel 74, Carbon 30.
- **Supercondutores de baixa Tc (convencionais, mediados por fônons) dominam o
  volume**, e os cupratos de alta Tc aparecem com **mais estruturas por
  material** — o 3DSC documenta que a razão high-Tc/low-Tc aumenta quando se
  conta estrutura em vez de material (Fig. 5a do paper). Ou seja: contar linhas
  já enviesa o peso para os dois lados.
- Hands-On ML, cap. 2 ("A Famous Example of Sampling Bias"): o dataset é uma
  amostra **não representativa** — o que existe é o que alguém mediu e publicou
  (viés de resposta/seleção). Nossa amostra é "o que a literatura escolheu
  medir", não "o que a natureza contém".
- "Intelligent but Unanchored" (arXiv 2612.27911, revisão de 130 datasets):
  os dados omitem condições de processo, tentativas falhas e incerteza; o
  gargalo é **como os dados estão organizados**, não o volume.

### 5.2 Filtragem — o que remover, separar ou marcar

1. **Dedupe por identidade de material, não por fórmula.** Usar
   `pymatgen.analysis.structure_matcher.StructureMatcher` (ltol/stol/angle_tol)
   agrupando por (fórmula reduzida, grupo espacial, protótipo). No 3DSC_ICSD há
   86.490 estruturas para 9.150 entradas (múltiplas temperaturas de cristal):
   manter **uma** estrutura representativa por material (menor energia ou mais
   próxima da temperatura do experimento) e guardar `n_structures`.
2. **Resolver Tc duplicado com regra explícita** (a de Stanev et al. 2018):
   Tc única → usa; múltiplas medições → média se o desvio-padrão < 5 K, senão
   exclui. Guardar `n_measurements` e `Tc_std` como colunas — são sinal de
   confiança, não lixo.
3. **Censura, nunca Tc = 0.** Não supercondutor confirmado → limite superior
   `L` por amostra (ex.: sem transição até 2 K) e loss censurada
   `−log Φ((log L − μ)/σ)` (README §3).
4. **Remover colunas que vazam o rótulo**: qualquer consequência da
   supercondução (gap supercondutor, queda de resistividade, Meissner) e
   qualquer derivado de composição na torre de física (README §2).
5. **Proveniência obrigatória**: fonte, versão, hash e data de download por
   linha. MP, OQMD, AFLOW e Alexandria compartilham estruturas do ICSD — o
   dedupe é **entre fontes** também; manter a fonte com propriedades mais
   completas e registrar as demais em `also_in`.
6. **Pressão**: o SuperCon **exclui hidretos de alta pressão**. Isso é um
   buraco silencioso: ou se adiciona a literatura de hidretos à parte, ou se
   marca explicitamente `pressure_state=absent` e se reporta a cobertura.
7. **Qualidade de DFT**: λ e ω_log variam com funcional e convergência. Marcar
   `quality_tier` (ex.: convergido / divergente / inconsistente entre fontes) e
   nunca misturar tiers sem flag.
8. **Imputação só dentro do fold de treino.** Hands-On ML, cap. 2 (Data
   Cleaning): o `Imputer` é ajustado no treino e aplicado em treino e teste —
   ajustar no dataset inteiro é vazamento. E não imputar com estatística
   dependente do rótulo (README §2.1).

### 5.3 Rebalanceamento e estratificação — o ponto do viés low-Tc

O risco que o usuário nomeou: o modelo aprende "cuprato/ferrita é
supercondutor" em vez da física. As alavancas, em ordem de prioridade:

1. **Split estratificado por família** (cuprates, ferrites, heavy fermions,
   oxides, Chevrel, carbon, others) e por **id de material** — nunca por linha.
   Hands-On ML, cap. 2: `StratifiedShuffleSplit` para preservar proporções; aqui
   a estratificação é por família, não por renda.
2. **Famílias inteiras escondidas** no teste (README §7): se o modelo só
   funciona em famílias vistas, ele decora química.
3. **Peso por família na loss** (inverso da frequência, com teto) e/ou
   **downsample do majoritário** (convencionais de baixa Tc) na cabeça de
   classificação. Cuidado: reweighting **muda a calibração** — recalibrar depois
   (ECE/cobertura) e reportar as duas versões.
4. **Métrica macro por família e por faixa de Tc** (baixa < 10 K, média 10–50 K,
   alta > 50 K): a média simples deixa o majoritário mandar no número. AIMA
   19.4.2: a loss tem de refletir a utilidade, não a frequência.
5. **Peso 1/n_structures** por material: evita que os cupratos (mais estruturas
   por material) ganhem peso extra só por terem mais linhas.
6. **Controle só-composição** e **probe de composição sobre o embedding da torre
   de física** (README §7): é o teste que delata o atalho químico.
7. **Estabilidade contrafactual**: perturbar a estrutura (transformações do
   estilo CrystalCLR) e ver se a previsão muda; se muda com perturbação que não
   altera a física, o modelo está lendo química/ruído.
8. **PU learning para "não identificado"**: conhecidos são positivos, o resto é
   não rotulado — nunca negativo (README §3 e §7).
9. **Ablação de missingness** (README §2.1): se o padrão de ausência separa as
   famílias, o modelo aprende o atalho do missingness.

### 5.4 Organização — esquema canônico

Tabela única (Parquet + JSONL), uma linha por material:

```
material_id, source, source_version, source_hash, formula_reduced,
spacegroup, structure_cif, has_cif, family, is_organic, label_state,
Tc_K, Tc_std, n_measurements, Tc_censoring_L, pressure_GPa, pressure_state,
DOS_EF, lambda, omega_log, debye_T, e_above_hull, band_gap,
missingness_mask, quality_tier, tc_flags, n_structures, split,
family_holdout, also_in, formation_energy, bulk_modulus, shear_modulus,
eps_static, magmom, phonon_freq, prop_sources
```

37 colunas. As que não estavam no esquema original:

- `has_cif` (bool) — a consolidação decide sem decodificar o CIF (ele é 78% dos
  bytes de cada parte).
- `is_organic` (bool) — tem C e H na fórmula. A família `organic` vem antes de
  `carbon` e `oxide` no `infer_family`.
- `also_in` — todas as fontes que contribuíram para aquela fórmula.
- `prop_sources` — qual fonte deu cada propriedade (coalesce por coluna).
- `tc_flags` — marca Tc implausível removido.
- `formation_energy`, `bulk_modulus`, `shear_modulus`, `eps_static`,
  `magmom`, `phonon_freq` — propriedades DFT.

- `label_state` ∈ {superconductor, unidentified, confirmed_non_sc}.
- `pressure_state` ∈ {ambient, measured, absent}.
- `missingness_mask`: um bit por propriedade (ausente ≠ mascarado, README §2).
- `split` gerado **uma vez** e commitado; `family_holdout` marca as famílias
  escondidas.
- Versionar no Hugging Face com dataset card (hash de cada fonte, contagens por
  família, taxa de ausência por propriedade).

### 5.5 Pipeline, na ordem

1. Ingestão bruta (download, hash, versão).
2. Normalização (fórmula, estrutura, unidades: Tc em K, P em GPa).
3. Dedupe (StructureMatcher, entre fontes).
4. Resolução de rótulo (regra de Tc, censura L, label_state).
5. Atribuição de família (regra por estrutura: planos CuO₂ → cuprate, Fe-As/Fe-Se
   → ferrite etc., ou o agrupamento automático do 3DSC).
6. Join de propriedades (MP/OQMD/AFLOW/Alexandria/JARVIS/phonon DB) com
   proveniência por propriedade.
7. Auditoria de ausência (taxa por propriedade × família × label_state).
8. Geração de splits (estratificado por família, por material, com proveniência).
9. Congelar e publicar no HF com card e estatísticas.

### 5.6 Gate antes de treinar (checagens obrigatórias)

- Nenhum material em dois splits (StructureMatcher).
- Nenhuma família em treino e no teste de família escondida.
- Tabela de taxa de ausência impressa; se uma propriedade falta só para um
  `label_state`, flag.
- Distribuição de Tc por split compatível.
- Fórmula duplicada = 0.
- Nenhuma coluna de vazamento.
- Baselines (Allen–Dynes, só-composição) calculados nos mesmos splits.

### 5.7 O que os livros dizem (referência)

- **Hands-On ML, cap. 2**: sampling bias / nonresponse bias; amostra não
  representativa; `StratifiedShuffleSplit`; Data Cleaning com `Imputer`
  ajustado só no treino; data snooping.
- **Hands-On ML, cap. 3**: precisão/recall e escolha do ponto de operação pelo
  custo.
- **AIMA 19.4.1**: seleção de modelo contra validação *held-out*.
- **AIMA 19.4.2**: maximizar utilidade, não acurácia — a loss reflete o custo.
- **AIMA 21.5**: generalização — arquitetura, regularização, perturbação.
- **AIMA 13.5**: grafo causal e confundidores (o que "aprender física" exige).

## 6. Onde o pipeline roda

Verificado em 2026-12-21 (docs oficiais do Hub, API do HF e teste local com
DuckDB).

### 6.1 Papéis

- **Hugging Face Hub** — armazenamento versionado e camada de consulta. O
  dataset canônico (§5.4) vive aqui em Parquet + dataset card.
- **HF Jobs** — execução da ingestão e da curadoria na nuvem, com saída de rede
  para baixar das fontes originais (Figshare, MDR do NIMS, API do MP, dump do
  OQMD) e escrever o resultado no Hub no mesmo Job.
- **Kaggle** — treino pesado (GNN, two-tower). Não cabe no crédito de CPU.
- **Local** — auditoria e gate via DuckDB `hf://`, sem baixar nada.

### 6.2 Crédito e hardware (PRO)

PRO custa US$ 9/mês e inclui **US$ 2/mês de compute**, que valem para Jobs.
Jobs exigem saldo positivo.

| Flavor | vCPU | RAM | Disco efêmero | US$/h | Horas com US$ 2 |
|---|---|---|---|---|---|
| CPU Basic | 2 | 16 GB | 50 GB | 0.01 | ~200 |
| CPU Upgrade | 8 | 32 GB | 50 GB | 0.03 | ~66 |
| CPU XL | 16 | 124 GB | 1000 GB | 1.00 | ~2 |
| CPU Performance | 32 | 256 GB | 1024 GB | 1.90 | ~1 |

Storage: free é best-effort no público e 100 GB no privado; PRO dá até 10 TB
públicos incluídos e 1 TB privado.

### 6.3 O que cabe em cada fonte

| Fonte | Tamanho | Onde processar |
|---|---|---|
| 3DSC (Figshare) | pequeno | CPU Basic |
| SuperCon (MDR/NIMS) | pequeno | CPU Basic |
| MP dump (`all_mp_tasks`) | 14 GB | CPU Basic (cabe nos 50 GB) |
| OQMD dump MySQL | ~100 GB | **em partes**, CPU Upgrade (ver 6.4) |
| OMAT24 | centenas de GB | já está no Hub; não baixar |

### 6.4 OQMD em partes (CPU Upgrade)

O dump MySQL do OQMD (~100 GB, v1.7) não cabe nos 50 GB de disco efêmero do
CPU Basic nem do CPU Upgrade. O processamento é feito **em partes**, com o
CPU Upgrade (8 vCPU, 32 GB RAM, US$ 0.03/h):

1. **Baixar só o necessário.** O dump é um arquivo MySQL; em vez de baixar
   tudo, baixar por tabela/partição (ou usar o dump compactado e extrair
   apenas as tabelas de estrutura e propriedades).
2. **Fatiar por faixa de id de material** (ex.: 50 mil ids por parte). Cada
   parte cabe com folga nos 50 GB de disco e nos 32 GB de RAM.
3. **Um Job por parte**, com `--timeout` e retomada idempotente: o script
   grava `part_<i>.parquet` no Hub e registra o último id concluído; se o Job
   morrer, o próximo parte dali.
4. **Consolidar no fim**: um Job leve lê as partes via `hf://` (DuckDB/Polars)
   e escreve o Parquet único com o esquema canônico.
5. **Custo estimado**: ~66 h de CPU Upgrade com US$ 2/mês; se o processamento
   total passar disso, dividir entre meses ou usar CPU Basic para as partes
   menores (o gargalo é disco, não CPU).

### 6.5 Fluxo

```
Job (CPU Basic / CPU Upgrade)
  ├─ baixa da fonte original (Figshare / MDR / API MP / dump OQMD em partes)
  ├─ normaliza, deduplica (StructureMatcher), atribui família, gera splits
  └─ push Parquet + dataset card → Hub
        ↓
DuckDB hf:// (auditoria, gate §5.6, baselines)   [local, sem download]
        ↓
Kaggle (treino GNN / two-tower)
```

### 6.6 Cuidados

- `HF_TOKEN` vai como *secret* do Job, nunca no código.
- Job tem timeout: partes pequenas e retomada idempotente.
- O caminho `hf://` usa o layout real dos arquivos (`data/train-*.parquet`),
  não o caminho convertido do `datasets-server`.
- O `datasets-server` só consulta dataset "válido" (viewer habilitado); para
  os demais, usar DuckDB `hf://` direto.
- Sem crédito (conta free), Jobs não rodam; a ingestão pode ser feita no
  Kaggle ou localmente, e o Hub continua servindo de armazenamento e consulta.

## Fontes

- SuperCon (NIMS) — https://doi.org/10.48505/nims.3739
- 3DSC (SuperCon casado com MP/ICSD) — https://doi.org/10.6084/m9.figshare.c.6914407.v1
- JARVIS-DFT 3D — https://doi.org/10.6084/m9.figshare.6815699.v11
- Materials Project — https://materialsproject.org ; API
  https://api.materialsproject.org
- OQMD — https://oqmd.org/download
- AFLOW / AFLOWLIB — https://aflow.org
- Alexandria — https://alexandria.icams.rub.de
- OMat24 — https://huggingface.co/facebook/OMAT24
- Matbench — https://matbench.materialsproject.org
- Matbench Discovery — https://matbench-discovery.materialsproject.org ;
  Riebesell et al., Nature Machine Intelligence 7, 836–847 (2025)
- MP Phonon Database v1.1 — Zenodo registro 20196565
- PhononDB — https://phonondb.org
- "Intelligent but Unanchored" — arXiv 2612.27911
- 3DSC — Sommer, Willa, Schmalian et al., Sci. Data 10, 816 (2023) —
  https://doi.org/10.1038/s41597-023-02721-y ; código
  https://github.com/aimat-lab/3DSC
- Géron, *Hands-On Machine Learning* — cap. 2 e 3 (livro do catálogo)
- Russell & Norvig, *AIMA* — 13.5, 19.4, 21.5 (livro do catálogo)
- Estado de ingestão (§0) — `audit.json` do repo
  https://huggingface.co/datasets/Lumazini-Code/delta-supercon (gerado em
  2026-12-22T04:07:33Z) para o canonical; listagem de `parts/*/*.parquet` do
  mesmo repo para o estado de digest. Contagens de partes e bytes medidas em
  2026-12-22 via `HfApi.dataset_info(files_metadata=True)`.
- OMat24: dados em https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/
  (não no Hub — o repo `facebook/OMAT24` só tem README e `references/`);
  split de 1M em `251210/omat24_1M_251210.tar.gz`, 2,27 GB, 1.009.850 linhas
  em 11 subdatasets, conforme o README do repo.
