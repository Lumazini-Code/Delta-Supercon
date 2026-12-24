# Estudo de arquitetura do modelo — Delta-SuperCon

Levantamento feito em 2026-12-21 a partir do estado real do dataset montado
(`data/processed/audit.json`), dos dois livros do catálogo (Hands-On ML, AIMA)
e da literatura de ML para materiais. Onde o número não foi confirmado na
fonte, está marcado.

## 0. O fato que decide a arquitetura: a torre de física está vazia

O plano (`docs/PROJECT.md`) desenha um two-tower com a torre 2 recebendo DOS(E_F),
λ, ω_log, Debye, hull, banda e fônons. O dataset montado mostra outra coisa:

| propriedade | preenchimento (2026-12-22, 3.723.512 linhas) |
|---|---|
| `lambda`, `omega_log`, `DOS_EF` | **0%** |
| `phonon_freq` | 0,03% |
| `debye_T` | 0,13% |
| `bulk_modulus`, `shear_modulus` | 0,66% |
| `eps_static` | 1,19% |
| `band_gap` | 90,1% |
| `magmom` | 79,9% |
| `e_above_hull` | 99,4% |
| `formation_energy` | 99,5% |
| `spacegroup`, `structure_cif` | 100% |

> **Nota (2026-12-22):** a tabela original desta seção era da execução local de
> 2026-12-21 (18.470 linhas, 5.759 com estrutura). O canonical no Hub tem
> 3.723.512 linhas e 100% de `structure_cif` — a conclusão sobre a torre de
> física **continua válida** (`lambda`, `omega_log` e `DOS_EF` seguem em 0%),
> mas o resto do preenchimento mudou muito.

Consequências diretas:

- **Não existe hoje um two-tower treinável.** A torre 2 não tem entrada: sem
  `lambda`, `omega_log` e `DOS_EF`, o que sobra é o conjunto DFT esparso
  {band_gap, e_above_hull, formation_energy, debye_T, módulos elásticos,
  magmom} — um modelo tabular esparso, não uma "torre de física".
- **O alinhamento contrastivo entre torres não tem par.** Ele exige
  (estrutura, propriedades) do mesmo material. Hoje há 3.723.512 estruturas
  (100% com CIF), mas `lambda`/`omega_log`/`DOS_EF` continuam em 0%.
- **A decisão de arquitetura é, antes de tudo, uma decisão de dados**: ou se
  calcula λ/ω_log/DOS(E_F) para um subconjunto (DFPT, caro), ou se aceita que a
  "física" disponível é o conjunto {band_gap, e_above_hull, formation_energy,
  debye_T, módulos elásticos, magmom} e se desenha o modelo para ele.

O resto deste documento assume o segundo caminho (o único executável agora) e
aponta onde o primeiro mudaria a decisão.

## 1. Auto-supervisionado é a escolha certa?

**Resposta curta: não como fase principal, no tamanho de dados que temos.**

### O que a literatura mostra

- **Crystal Twins** (Magar et al., npj Comput. Mater. 2022) é o SSL de
  cristais com backbone CGCNN (Barlow Twins / SimCLR). Ganho modesto sobre
  CGCNN do zero.
- **SPMat** (Commun. Mater. 2025, arXiv 2504.20112) compara SSL (SimCLR, Barlow
  Twins) com **pré-treino supervisionado** usando rótulos de classe do MP como
  rótulos substitutos, em 121 mil estruturas. O pré-treino supervisionado
  **supera o SSL em todas as propriedades testadas**; o `band_gap` foi o melhor
  rótulo substituto em 4 de 5 casos.
- **Mole-BERT** (ICLR 2023) mostra que mascarar atributos de átomo (AttrMask)
  aprende pouco porque o vocabulário de átomos é pequeno e desbalanceado; o
  masked atom modeling só funciona com um tokenizador VQ-VAE que amplia o
  vocabulário.

### Por que o SSL não paga aqui

- SSL precisa de volume: 100 mil+ estruturas não rotuladas. Hoje temos
  **3.723.512** com estrutura (100% com CIF) — o volume deixou de ser o
  impedimento; o que falta é rótulo de física (λ, ω_log, DOS(E_F) em 0%).
- O mascaramento de propriedades (a ideia da Fase 1) só pode mascarar o que
  existe: `band_gap` em 90% e `e_above_hull` em 99,4% das linhas. Ainda assim,
  mascarar duas colunas não gera representação de física.
- O padrão de ausência é MNAR (o próprio `docs/PROJECT.md` §2.1 avisa): o token
  "ausente" vira atalho de família. SSL sobre dados MNAR aprende o atalho mais
  rápido que a física. **Medido (2026-12-24)**: regressão logística com só os 12
  bits de ausência prevendo `superconductor` dá **AUC 0,960** no dataset
  inteiro (4,1 M linhas) e 0,707 em `n_props` ≥ 9; só com `n_props` (um número)
  0,874. É o teto do atalho: todo modelo de classificação tem de ser comparado
  contra esse piso, e no regime completo (12 propriedades) a máscara é constante,
  então o atalho não existe. Ver `docs/DATASETS.md` §0.3.1.

### O que fazer em vez disso (em ordem)

1. **Encoder de estrutura pré-treinado de fora.** MACE-MP-0, CHGNet ou M3GNet
   foram pré-treinados em 150 mil+ estruturas com forças (MPtrj). Usar como
   encoder congelado e treinar só as cabeças é o caminho de maior retorno e
   custo zero de pré-treino. No Matbench Discovery (Riebesell et al., Nature
   Machine Intelligence 7, 836–847, 2025) os modelos MACE dominam; a variante
   de 16 M parâmetros atingiu F1 0,64 e DAF 3,13 (a de 2 M foi a submissão
   original).
2. **Pré-treino supervisionado multi-tarefa** nos rótulos DFT que existem
   (`band_gap`, `e_above_hull`, `formation_energy`, `debye_T`, módulos
   elásticos, `magmom`). É o resultado do SPMat aplicado ao nosso caso: o
   encoder aprende física porque é forçado a prever física, não porque
   reconstrói a entrada.
3. **SSL só como auxiliar**, se sobrar: loss contrastiva estrutura↔propriedades,
   com peso pequeno. Não como fase 1 isolada.

## 2. Arquiteturas candidatas

| opção | encoder | params (ordem) | prós | contras |
|---|---|---|---|---|
| A. GNN do zero multi-tarefa | CGCNN (atom 64, 3 conv, hidden 128) | ~1–2 M | simples, treina em 5,7 mil, baseline forte | teto de acurácia menor |
| B. GNN de linha do zero | ALIGNN (emb 64, hidden 256, 4 camadas) | alguns M (não confirmei o número exato) | melhor que CGCNN em propriedades | mais parâmetros, mais dados |
| C. Foundation model congelado | MACE-MP-0 / CHGNet | 2–16 M (o encoder) + cabeças | melhor representação, zero pré-treino | inferência mais cara; features de força não são o alvo |
| D. Transformer de cristal | CTGNN (arXiv 2405.11502) | maior | captura relação intra-cristal | precisa de mais dados que temos |
| E. Two-tower contrastivo | CGCNN + MLP | ~2 M | é o plano original | **não treinável hoje** (torre 2 vazia) |

**Recomendação:** começar por **A** (CGCNN multi-tarefa, do zero) como
baseline arquitetural, e em paralelo **C** (MACE-MP-0 congelado + cabeças) como
comparação. **B** e **D** só depois de A/C mostrarem que o gargalo é
capacidade, não dados. **E** fica bloqueado até existir λ/ω_log/DOS.

### Por que A antes de C

- A é o piso: se um CGCNN de 1–2 M não supera o baseline tabular (GBM sobre
  escalares) e o só-composição, o problema é o descritor, não a arquitetura
  (é a ordem do `docs/PROJECT.md` §9, itens 2–4).
- C é o teto prático: se C não supera A, o gargalo é o rótulo (Tc ruidoso,
  censura, família), não o encoder.

## 3. Quantidade de parâmetros

- **Regra prática**: do zero, ~100–1000 amostras por parâmetro para não
  decorar. Com 3,7 M estruturas, o teto deixa de ser o número de amostras —
  mas o número de **rótulos de Tc** (18.077) continua sendo o limite real.
- **CGCNN de referência**: `atom_fea_len=64`, `n_conv=3`, `h_fea_len=128`
  (confirmado no código). É a faixa de 1–2 M.
- **MACE-MP-0**: 2 M (submissão original) a 16 M (variante que fez F1 0,64 no
  Matbench Discovery).
- **Cabeças**: pequenas. MLP de 2 camadas 256→128 por propriedade, ~50 k
  parâmetros cada. A torre de física (se existir) é um MLP de 0,1–0,5 M.
- **Não passar de ~5 M no total** enquanto houver 18 mil rótulos de Tc. Acima
  disso, o risco de decorar família é maior que o ganho.

## 4. Quais features devem ser alvo da loss

### Alvos primários (o que o modelo tem de prever)

1. **`log(Tc)`** — com **loss censurada** para `confirmed_non_sc`:
   `−log Φ((log L − μ(x)) / σ(x))`, com `L` por amostra (`Tc_censoring_L`).
   Nunca Tc = 0. `unidentified` não entra na loss de Tc.
2. **`log(1 + P)`** — pressão em GPa, com token separado para "ambiente" e
   "ausente". Só 3 linhas têm pressão medida hoje; a cabeça existe mas não
   treina.

### Alvos auxiliares (o que força o encoder a aprender física)

Estes são os que dão sinal hoje, porque têm 5–32% de preenchimento:

- `band_gap` (32,8%)
- `e_above_hull` (32,8%)
- `formation_energy` (11,6%)
- `debye_T` (4,8%)
- `bulk_modulus`, `shear_modulus`, `eps_static`, `magmom` (4–11%)

Cada um com **NLL gaussiana heteroscedástica** (prevê μ e log σ), piso em σ e
clipping de log σ — sem isso a NLL é minimizada inflando σ sem aprender nada
(`docs/PROJECT.md` §4).

### Alvo de classificação

- `label_state` (3 classes) como cabeça auxiliar, com peso de classe. É o
  rótulo; usar como auxiliar é o que o SPMat chama de pré-treino supervisionado.

### O que NÃO deve ser alvo

- **`missingness_mask`** — é o atalho MNAR. Nunca como alvo nem como feature
  explícita; o token "ausente" já entra como valor, e a ablação do §2.1 mede se
  ele virou atalho.
- **Qualquer consequência da supercondução** (gap supercondutor, Meissner,
  Hc1/Hc2, queda de resistividade) — proibido na entrada.
- **Composição** na torre de física (fórmula, fração elementar, número atômico,
  contagens) — a única composição visível é a implícita no grafo da torre 1.
- **`Tc_supercon` do JARVIS** — é rótulo calculado, não experimental.

### Pesos entre alvos

- **Incerteza (Kendall & Gal)**: cada tarefa aprende um `log σ_task` e a loss
  total é `Σ (1/2σ²) L_task + log σ`. Evita escolher peso na mão e deixa o
  modelo dizer qual tarefa é ruidosa.
- Alternativa mais simples: pesos fixos normalizados por escala do alvo
  (cada propriedade padronizada), com `Tc` recebendo peso maior.
- **Peso por família** (inverso da frequência, com teto) na cabeça de
  classificação — e **recalibrar depois**, porque reweighting muda a calibração.

## 5. Construção do grafo (torre 1)

- **Cutoff**: 8 Å com até 12 vizinhos (padrão CGCNN); ALIGNN usa 8 Å com
  grafo de linha (ângulos).
- **Features de átomo**: one-hot dos 92 elementos + 9 propriedades atômicas
  (eletronegatividade, raio covalente, grupo, período, etc.). É composição
  implícita — permitida na torre 1 por construção.
- **Features de aresta**: distância expandida em base gaussiana (40 centros,
  0–8 Å).
- **Pooling**: média (ou atenção) sobre átomos → vetor de cristal.
- **Normalização**: cada alvo padronizado no treino (média/desvio do fold de
  treino), nunca no dataset inteiro.

## 6. Treino e estabilidade

- **Ordem**: (1) baseline tabular GBM sobre escalares; (2) baseline
  só-composição (fração elementar); (3) CGCNN multi-tarefa do zero; (4)
  MACE-MP-0 congelado + cabeças; (5) fine-tune do encoder com LR baixo.
- **Congelar e descongelar**: comece com o encoder congelado e só as cabeças;
  depois descongele com LR 10× menor. Mantenha as losses auxiliares com peso
  menor para não esquecer a física.
- **Regularização**: dropout 0,1–0,2, weight decay 1e-4, early stopping na
  validação por família (não na aleatória).
- **Incerteza epistêmica**: ensemble de 5 modelos (ou MC-dropout) para
  descoberta; a σ da NLL cobre só ruído aleatório. Medir cobertura calibrada
  (fração dos reais dentro do intervalo) e ECE antes de usar σ como confiança.
- **Batch**: 64–128 estruturas; AdamW, LR 1e-3 (cabeças) / 1e-4 (encoder),
  cosine schedule.
- **Semente e split congelados**: o split já é por família e por material;
  congelar em arquivo para não regerar a cada execução.

## 7. Avaliação (fixada antes de treinar)

- **PR-AUC**, precisão@K e recall@K por família (positivo raro, custo
  assimétrico).
- **MAPE em log(Tc)** e erro em log(Tc) — não RMSE em K, que é dominado pelos
  cupratos de alta Tc.
- **Cobertura calibrada** e ECE dos intervalos.
- **Família escondida**: `heavy_fermion` já está inteira no teste; reportar
  separado.
- **Regime esparso vs completo**: métrica nos dois (o completo é quase vazio
  hoje — só `band_gap`+`e_above_hull`).
- **Ablação de missingness**: trocar o padrão de ausência e ver quanto o score
  muda.
- **Baselines obrigatórios**: Allen–Dynes (não calculável sem λ/ω_log — o gate
  já registra isso), só-composição, tabular GBM.
- **Cuidado com números da literatura**: Zhang et al. 2024 (Sci. China Mater.)
  reporta R² 0,962 e RMSE 6,192 K para GNN de estrutura em Tc — mas é
  provavelmente split aleatório com duplicatas de fórmula. Nosso split é por
  família e por material, então os números não são comparáveis.

## 8. Decisões tomadas (2026-12-21)

1. **Torre de física esparsa — aceita.** Não se força uma arquitetura que não
   tem o que aprender: sem λ/ω_log/DOS(E_F), a torre 2 é o conjunto DFT
   esparso {band_gap, e_above_hull, formation_energy, debye_T, módulos
   elásticos, magmom}. O two-tower contrastivo fica fora até existir dado de
   entrada para a torre 2.
2. **Encoder: CGCNN do zero (A) e MACE-MP-0 congelado (C) em paralelo**, com
   comparação de desempenho nos mesmos splits para decidir qual fica. A é o
   piso (se não supera o baseline tabular e o só-composição, o problema é o
   descritor); C é o teto prático (se não supera A, o gargalo é o rótulo).
3. **Pré-treino supervisionado multi-tarefa** nos rótulos DFT que existem
   (band_gap, e_above_hull, formation_energy, debye_T, módulos elásticos,
   magmom) — é o resultado do SPMat aplicado ao nosso caso. SSL só como
   auxiliar, com peso pequeno, se sobrar.
4. **Alvo de Tc: log(Tc) com loss censurada** `−log Φ((log L − μ)/σ)` e `L`
   por amostra. `unidentified` não entra na loss de Tc; nunca Tc = 0.
5. **Ensemble de 5 modelos** para incerteza epistêmica desde o início (a σ da
   NLL cobre só ruído aleatório).
6. **Congelar o split em arquivo** e commitar (hoje é regerado com seed fixa).
7. **Pesos entre tarefas**: incerteza de Kendall & Gal
   (`Σ (1/2σ²)L_task + log σ`), com peso por família na cabeça de
   classificação e recalibração depois.

### Classificação por faixa de Tc — decidido: não como alvo principal

A alternativa era discretizar Tc em faixas (baixa < 10 K, média 10–77 K, alta
≥ 77 K) e treinar um classificador. É o que Wang et al. 2025 (Appl. Phys. A
131, 622) fazem no SuperCon: 91% de F1 com random forest usando só a fórmula
química. Medido no dataset da execução de 2026-12-21 (14.069 supercondutores
com Tc; hoje são 14.183):

| faixa | n | fração cuprate |
|---|---|---|
| baixa < 10 K | 6.770 | 3,2% |
| média 10–77 K | 5.708 | 56,6% |
| alta ≥ 77 K | 1.591 | **99,2%** (12 não-cuprates) |

Por que não serve como alvo principal:

1. **A faixa "alta" é um detector de cuprato.** 1.591 de 1.603 são cuprates.
   Um baseline trivial "cuprate ⇒ alta" já dá acurácia 0,578 e F1 macro 0,435;
   "maioria por família" dá 0,755 e 0,531. O classificador aprende família, que
   é exatamente o atalho que o projeto existe para evitar (docs/PROJECT.md §1). O
   F1 de 91% da literatura é provavelmente inflado por isso e por split
   aleatório com fórmulas duplicadas.
2. **Joga fora a censura.** 1.495 `confirmed_non_sc` têm `L` (mediana 2,0 K;
   235 com L < 1 K, 1.260 com L ≥ 1 K). Numa classificação de 3 classes eles
   viram "baixa" — indistinguíveis de um supercondutor com Tc = 1,5 K (temos
   1.938 com Tc < 2 K e 4.545 com Tc < 5 K) — ou são descartados. A loss
   censurada usa o `L` exato de cada amostra.
3. **Corta a distribuição no ponto mais denso.** Quantis de Tc: 10% 1,5 K;
   25% 3,6 K; 50% 11,0 K; 75% 36,9 K; 90% 80,0 K. A mediana (11 K) cai em cima
   do limite de 10 K; 57 amostras têm Tc exatamente 10 K e 31 exatamente 77 K.
4. **Quebra a pergunta inversa e o perfil esperado** (docs/PROJECT.md §6): "que
   perfil físico tem um material com Tc = 45 K" não se responde com 3 classes.
5. **Quebra a comparação com Allen–Dynes**, que devolve Tc contínuo.
6. **A métrica esconde o erro.** Prever 76 K para 78 K é erro de fronteira, não
   erro de física. MAPE em log(Tc) é a métrica honesta.

O que **entra** no lugar:

- **Alvo principal continua log(Tc) com loss censurada.**
- **Cabeça binária "alta-Tc" (Tc ≥ 77 K)** como auxiliar/diagnóstica: mapeia
  direto na decisão de descoberta (positivo raro, custo assimétrico) e dá
  PR-AUC. É a pergunta de triagem que importa.
- **Baseline só-família de 3 classes** como controle no gate: acurácia 0,755 e
  F1 macro 0,531. Qualquer classificador tem de bater isso para alegar que
  aprendeu física. É barato e é o número que o F1 de 91% da literatura não
  reporta.
- Se ainda se quiser a comparação por faixa, usar **regressão ordinal**
  (CORAL/CORN) em vez de multiclass, porque as faixas são ordenadas — mas
  continua sendo diagnóstico, não alvo.

### Ainda em aberto

- **λ/ω_log/DOS(E_F)**: calcular DFPT para um subconjunto (HPC) ou ficar só
  com o conjunto DFT esparso? Hoje a decisão é ficar com o esparso; DFPT
  continua como possibilidade futura.

## Fontes

Livros do catálogo (via `book_list`/`book_read`):

- Géron, *Hands-On Machine Learning with Scikit-Learn and TensorFlow* — cap. 2
  (viés de amostragem, imputação só no treino), cap. 3 (precisão/recall e ponto
  de operação), cap. 11 (regularização, dropout), cap. 15 (autoencoders,
  pré-treino não supervisionado).
- Russell & Norvig, *Artificial Intelligence: A Modern Approach* — 19.4.1
  (seleção de modelo contra validação held-out), 19.4.2 (maximizar utilidade,
  não acurácia), 21.5 (generalização), 13.5 (grafo causal e confundidores).

Literatura (verificada por `web_search` em 2026-12-21):

- Xie & Grossman, *Crystal Graph Convolutional Neural Networks*, Phys. Rev.
  Lett. 120, 145301 (2018) — https://arxiv.org/abs/1710.10324 ; código
  https://github.com/txie-93/cgcnn (hyperparams `atom_fea_len=64`, `n_conv=3`,
  `h_fea_len=128`).
- Choudhary & DeCost, *Atomistic Line Graph Neural Network (ALIGNN)*, npj
  Comput. Mater. 7, 185 (2021) — https://atomgptlab.github.io/alignn/ ;
  https://github.com/atomgptlab/alignn
- Magar, Wang & Barati Farimani, *Crystal Twins: Self-supervised Learning for
  Crystalline Material Property Prediction*, npj Comput. Mater. 8, 231 (2022) —
  https://arxiv.org/abs/2205.01893
- *Supervised Pretraining for Material Property Prediction* (SPMat), Commun.
  Mater. (2025) — https://arxiv.org/abs/2504.20112 ;
  https://www.nature.com/articles/s43246-025-00999-6 ; código
  https://github.com/machine-intelligence-lab-wvu/SPMat
- *Mole-BERT: Rethinking Pre-training Graph Neural Networks for Molecules*,
  ICLR 2023 — https://iclr.cc/virtual/2023/poster/10717
- Riebesell et al., *A framework to evaluate machine learning crystal stability
  predictions* (Matbench Discovery), Nature Machine Intelligence 7, 836–847
  (2025) — https://matbench-discovery.materialsproject.org/ ; leaderboard e
  checkpoints MACE:
  https://github.com/janosh/matbench-discovery/tree/main/matbench_discovery/models/mace
  (MACE-MP-0 de 2 M parâmetros na submissão original; variante de 16 M com
  F1 0,64 e DAF 3,13).
- *CTGNN: Crystal Transformer Graph Neural Network*, arXiv 2405.11502 (2024) —
  https://arxiv.org/abs/2405.11502
- Zhang et al., *Crystal structure graph neural networks for high-performance
  superconducting critical temperature prediction*, Sci. China Mater. 67,
  3253–3261 (2024) — https://doi.org/10.1007/s40843-024-3026-8 (R² 0,962 e
  RMSE 6,192 K; provavelmente split aleatório com duplicatas de fórmula — não
  comparável ao nosso split por família).
- *Equivariant Graph Neural Networks for Prediction of Tensor Material
  Properties*, arXiv 2406.03563 (2024) — https://arxiv.org/abs/2406.03563
- Wang, Yang, Shi et al., *Discovery of novel High-Tc superconductors via
  machine learning-based random forest model*, Appl. Phys. A 131, 622 (2025) —
  https://doi.org/10.1007/s00339-025-08758-7 (16.413 compostos do SuperCon;
  classificação em baixa < 10 K / média 10–77 K / alta ≥ 77 K com 91% de F1)
- *A deep learning approach to censored regression* (Tobit likelihood,
  censored MSE/MAE) — https://link.springer.com/article/10.1007/s10044-024-01216-9
- *Deriving the Left-Censored Tobit Likelihood* —
  https://www.clinicalbiostats.com/tutorials/graduate-statistics-econometrics/deriving-the-left-censored-tobit-likelihood/
- *Two-Tower Encoder Architecture* (dual encoder, alinhamento contrastivo) —
  https://www.emergentmind.com/topics/two-tower-encoder-architecture

Dados do próprio projeto:

- `audit.json` do repo no Hub — taxas de preenchimento, contagens, gate
  (execução de 2026-12-22, 3.723.512 linhas). O `data/processed/audit.json`
  local é da execução antiga (18.470 linhas).
- `data/raw/RAW.md` — proveniência e hash de cada fonte baixada.
- `docs/DATASETS.md` — levantamento das fontes e regras de curadoria.
