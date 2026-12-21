# Delta-SuperCon — levantamento de datasets

Levantamento feito em 2026-12-21. Números conferidos nas fontes citadas; onde a
fonte não fecha o número, está marcado como "não confirmado".

## 1. Estrutura cristalina + propriedades DFT (grandes)

| Dataset | Tamanho | Conteúdo | Acesso |
|---|---|---|---|
| **Materials Project (MP)** | 154.719 estruturas na v2022.10.28 (Matbench Discovery); >200 mil entradas hoje | estrutura relaxada, energia de formação, e_above_hull, band gap, DOS, elasticidade, magnetismo | API com chave; dump público no Figshare (14 GB, `all_mp_tasks`) |
| **OQMD** | 1,3 milhão+ materiais (v1.7, maio/2025) | GGA-PBE consistente, formação, hull, estrutura | dump MySQL (~100 GB), oqmd.org/download |
| **AFLOW (AFLOWLIB)** | >3 milhões de compostos | estrutura, gap, Debye (modelo quase-harmônico), elasticidade | aflow.org, API REST |
| **Alexandria** | 5,8 milhões de estruturas (expansão 2025; 175 mil no hull); sAlex25 com 14 M fora do equilíbrio (forças/tensões) | estrutura, energia, hull | alexandria.icams.rub.de; sAlex no Matbench Discovery |
| **JARVIS-DFT (NIST)** | ~75–76 mil materiais | optb88vdw/TBmBJ, gap, fônons, dielétrico, 2D (JARVIS-2D) | jarvis.nist.gov, API |
| **OMat24 (Meta FAIR)** | 110 M+ cálculos DFT (101 M de treino, ~3,2 M materiais distintos) | energia, forças, tensão — feito para MLIP | Hugging Face `facebook/OMAT24` (LMDB/ASE) |
| **GNoME (DeepMind)** | 2,2 M estruturas (380 mil estáveis) | estrutura + energia | dump público (Figshare) |
| **COD** | 520 mil+ estruturas experimentais (nov/2024) | CIF experimental | crystallography.net |
| **ICSD** | ~300 mil estruturas experimentais (não confirmado) | CIF experimental | comercial (licença) |
| **Matbench** | 13 tarefas (ex.: phonons 1.265, dielectric 4.764, expt_gap 4.604) | benchmark com splits fixos | matbench.materialsproject.org |
| **Matbench Discovery** | MP 154.719 treino + WBM 256.963 teste + sAlex ~10 M | benchmark de descoberta | matbench-discovery.materialsproject.org |

## 2. Fônons e acoplamento elétron-fônon (torre 2)

- **Materials Project Phonon Database v1.1** — 26.413 compostos, 85 GB, Zenodo
  (registro 20196565). Fônons, DOS, propriedades térmicas.
- **PhononDB (Togo)** — base de fônons de primeira ordem (phonopy);
  phonondb.org agrega OQMD, MP e Alexandria.
- **Phonix** — ~20.000 compostos não metálicos/não magnéticos, fônons
  anharmônicos (v2026.03.28.1).
- **Temperatura de Debye** — disponível no AFLOW (modelo quase-harmônico de
  Toher et al. 2014).
- **λ e ω_log**: **não existe banco aberto em escala**. O que há são benchmarks
  pequenos (ex.: `kunyuan/dfpt-lambda-benchmark`, 21 materiais com λ
  experimental vs DFPT) e cálculos DFPT/EPW caso a caso. É o buraco real do
  plano: λ e ω_log teriam de ser calculados (10²–10⁵ core-hours por material)
  ou extraídos de literatura.

## 3. Supercondutividade (rótulos e Tc)

- **SuperCon (NIMS)** — maior base de supercondutores experimentais; ~16.400
  compostos após a limpeza de Stanev et al. (2018). Disponível no MDR do NIMS
  (doi 10.48505/nims.3739), subconjuntos "óxido/metal" e "orgânico";
  **exclui hidretos de alta pressão**.
- **3DSC (Sommer et al., Scientific Data 2023)** — SuperCon + estrutura
  cristalina: **3DSC_MP** = 5.759 entradas / 5.773 estruturas; **3DSC_ICSD** =
  9.150 entradas / 86.490 estruturas. Figshare doi 10.6084/m9.figshare.c.6914407.v1;
  código em github.com/aimat-lab/3DSC.
- **UCI Superconductivity Data (Hamidieh 2018)** — 21.263 supercondutores com
  81 features + Tc (sem estrutura cristalina).
- **Zhang et al.** — 5.713 entradas SuperCon+ICSD.
- **OSC-Superconductor** (Hugging Face, FINAL-Bench) — desafio de
  supercondutividade d-wave em materiais 2D, 1K–10K entradas.
- Hugging Face: `shreyaspullehf/superconductor-3dsc`,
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
spacegroup, structure_cif, family, label_state, Tc_K, Tc_std, n_measurements,
Tc_censoring_L, pressure_GPa, pressure_state, DOS_EF, lambda, omega_log,
debye_T, e_above_hull, band_gap, missingness_mask, quality_tier,
n_structures, split, family_holdout
```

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
