# Validação de uma descoberta antes de publicar

Levantamento feito em 2026-12-21 nos dois livros do catálogo (Hands-On ML, AIMA)
e na literatura de descoberta de materiais. O objetivo é responder: **se o
modelo apontar um supercondutor novo ou um parâmetro físico que explique a
supercondutividade, o que precisa ser verdade antes de escrever o artigo?**

## 0. Três tipos de afirmação, três validações diferentes

Uma "descoberta" neste projeto pode ser uma de três coisas, e cada uma tem um
padrão de prova distinto:

| afirmação | exemplo | o que valida |
|---|---|---|
| **Material novo** | "este composto é supercondutor com Tc ≈ 40 K" | síntese + medição experimental |
| **Parâmetro físico** | "λ acima de X, com ω_log abaixo de Y, implica supercondutividade" | intervenção/contrafactual + DFT + literatura |
| **Método** | "o modelo prevê Tc melhor que o estado da arte" | benchmark, split held-out, baselines |

O erro mais comum é tratar as três com o mesmo teste. Um modelo com boa métrica
não prova que o material existe; um material sintetizado não prova que o
parâmetro é a causa.

## 1. Validação estatística (antes de qualquer coisa)

### 1.1 O que já está no protocolo do projeto

- **Split congelado em arquivo**, por família e por material, nunca por linha
  (Hands-On ML cap. 2: o test set é posto de lado e não se olha para ele até o
  fim; "data snooping" é o pecado).
- **Família inteira escondida** no teste (hoje `heavy_fermion`): se o modelo
  só funciona em famílias vistas, ele decora química.
- **Baselines obrigatórios**: Allen–Dynes, só-composição, tabular GBM. Sem eles
  não se sabe se o ganho é física ou reaprender a fórmula.
- **Métrica escolhida antes de treinar** (AIMA 19.4.1: a seleção de modelo é
  contra validação held-out, não contra o próprio desenho; 19.4.2: maximizar
  utilidade, não acurácia).

### 1.2 O que falta e é obrigatório para publicar

- **Pré-registro do protocolo.** Escrever antes de rodar: hipótese, métrica
  primária, splits, baselines, critério de sucesso. É o que a literatura de
  reprodutibilidade chama de *pre-registration* / *registered report* (FORS
  Guide 09, doi 10.24449/FG-2020-00009): reduz viés de relato e de publicação.
  No nosso caso: um arquivo `docs/PREREG.md` commitado antes do primeiro
  treino, com hash.
- **Controle de falsas descobertas (FDR).** Quando o modelo ranqueia milhares
  de candidatos, "os top 100" não é uma descoberta — é uma lista com uma taxa
  de erro desconhecida. O **AuditMatML** (arXiv 2612.20220) é o método mais
  recente: combina triagem guiada por piloto com uma auditoria conformal num
  pool fresco e controla o FDR; em 1,27 milhão de candidatos atingiu 97,7–100%
  do recall de um oráculo, e numa campanha sobre estruturas do GNoME confirmou
  335 cristais estáveis antes não verificados contra 21 do screening por prior
  histórico, com a auditoria custando 17% do compute total. É o que dá direito
  a dizer "com 90% de confiança, no máximo 10% dos nossos candidatos são
  falsos".
- **Predição conformal** para intervalos com cobertura garantida (não só a σ da
  NLL, que cobre ruído aleatório). Medir cobertura empírica e ECE.
- **Teste de permutação / nulo.** Embaralhar os rótulos e repetir o pipeline
  inteiro: a métrica tem de cair para o acaso. Se não cair, há vazamento.
- **Ablação de missingness** (já no docs/PROJECT.md §2.1): trocar o padrão de
  ausência e ver quanto o score muda. Se muda muito, o atalho é o missingness,
  não a física. **Piso medido (2026-12-24)**: só os 12 bits de ausência prevendo
  `superconductor` dão AUC 0,960 no dataset inteiro e 0,707 em n_props ≥ 9 —
  todo AUC de classificação tem de ser comparado contra esse número. Ver
  `docs/DATASETS.md` §0.3.1.
- **Múltiplas comparações.** Se testamos 20 propriedades e 7 famílias, algum
  resultado "significativo" aparece por acaso. Corrigir (Bonferroni, Benjamini–
  Hochberg) ou pré-registrar uma métrica primária.
- **Incerteza epistêmica** por ensemble (5 modelos) e **calibração** medida
  antes de usar σ como confiança.

## 2. Validação computacional (o material existe na DFT?)

Antes de dizer que um composto é supercondutor, ele tem de ser um composto
estável. O protocolo padrão de triagem (Matbench Discovery; guias de
estabilidade de fônons):

1. **Energia acima do hull** `ΔH`: filtro comum é `ΔH < 0,3 eV/atom`
   (alguns usam 0,1). O critério de "descoberta" do Matbench Discovery é o
   material ficar **sobre ou abaixo do hull convexo** das fases competidoras
   conhecidas no Materials Project — e o hull de referência é fixo, não depende
   da previsão do modelo.
2. **Estabilidade dinâmica**: cálculo de fônons por deslocamento finito
   (Phonopy, Quantum ESPRESSO `ph.x`). O composto é dinamicamente estável se
   **não houver frequências imaginárias** significativas na zona de Brillouin.
3. **Fases competidoras**: o composto não pode decompor em fases mais estáveis
   do mesmo sistema químico. É aqui que a maioria dos candidatos morre.
4. **Ordem magnética e spin-órbita**: para não convencionais (ferritas, heavy
   fermions), a fase magnética de referência muda o hull e o gap.
5. **Convergência e funcional**: repetir com outro funcional (PBE vs PBEsol vs
   optB88vdW vs HSE) e outra base/código (VASP vs QE). λ e ω_log variam com
   funcional e convergência — o `quality_tier` do dataset existe para isso.
6. **Benchmark contra o conhecido**: validar o critério computacional contra um
   conjunto de compostos **já sintetizados** (o estudo de Heusler usou 189
   compostos experimentais). Se o critério reprova metade dos conhecidos, o
   critério está errado.
7. **Incerteza de DFT**: quantificar (ASME VVUQ — Verification, Validation and
   Uncertainty Quantification; `VVUQ 1-2022` define a terminologia). Sem
   barra de erro, "estável" é uma afirmação sem grau.

Para supercondutividade especificamente, o passo seguinte é o **acoplamento
elétron-fônon**: calcular α²F(ω), λ e ω_log (DFPT/EPW) e comparar com a
fórmula de Allen–Dynes. O trabalho de Gibson et al. (npj Comput. Mater. 11, 7,
2025) mostra que dá para aprender a função espectral α²F(ω) com deep learning
"temperado" — é o caminho para prever λ/ω_log em escala, que hoje não temos.

## 3. Validação experimental (o material é supercondutor?)

Nenhuma afirmação de "novo supercondutor" se sustenta sem isto:

1. **Síntese** do composto (ou do filme/cristal) e **caracterização
   estrutural** por difração de raios X (XRD) — a estrutura medida tem de bater
   com a prevista.
2. **Resistividade vs temperatura**: queda abrupta a zero (ou a um valor
   consistente com o limite de detecção) em **duas configurações** (4 pontas,
   corrente e campo diferentes).
3. **Susceptibilidade magnética**: diamagnetismo de Meissner (blindagem) — é o
   que distingue supercondutividade de uma transição metálica qualquer.
4. **Calor específico**: salto em Tc (ΔC/γTc ≈ 1,43 no limite BCS fraco) —
   confirma o caráter bulk, não de superfície/filamento.
5. **Dependência com campo magnético** (Hc1/Hc2) e **com pressão** — separa
   convencional de não convencional e testa a previsão do modelo.
6. **Reprodução por grupo independente** (ou por outra amostra, outro forno):
   é o padrão-ouro de reprodutibilidade.
7. **Efeito isotópico** (se aplicável) — evidência direta de mecanismo
   fonônico.

O caso A-Lab é o exemplo de como isso pode dar errado. O artigo original
(Nature, 2023) reportou 41 compostos "novos" de 58 alvos em 17 dias. A crítica
de Leeman et al. (PRX Energy 3, 011002, 2024) concluiu que "nenhum material
novo foi descoberto naquele trabalho" e que dois terços dos sucessos alegados
eram provavelmente versões desordenadas de compostos já conhecidos — o erro
central é que a desordem (elementos compartilhando sítio cristalográfico) é
negligenciada na previsão, e o resultado é uma liga ou solução sólida já
conhecida. A resposta dos autores veio como correção em 2026: a novidade era
"nova para a plataforma de previsão, não necessariamente nova para a ciência",
e um composto foi removido por ter entrado por engano nos dados de treino.

A lição: **a síntese não é a prova; a caracterização é** — e "novo" precisa ser
definido contra a literatura, não contra o banco de treino.

## 4. Validação causal (o parâmetro explica a supercondutividade?)

Se a afirmação é "λ e ω_log definem a supercondutividade", isso é uma afirmação
**causal**, e o modelo é correlacional (docs/PROJECT.md §8; AIMA 13.5). O que é
preciso:

- **Grafo causal explícito**: composição → λ, ω_log; pressão → ω_log, λ;
  estrutura → banda, DOS. Nomear os confundidores (tamanho da célula, massa
  atômica, classe do material).
- **Critério back-door** (AIMA 13.5.1/13.5.2) para saber o que ajustar.
- **Intervenção**: mudar a estrutura (dopar, aplicar pressão) e ver se a
  propriedade prevista muda na direção certa. "Intervenção no espaço latente"
  é exploração, não `do`-operator, até haver validação em DFT/experimento.
- **Predição fora da amostra**: o parâmetro tem de prever Tc em famílias que o
  modelo nunca viu (é o que a família holdout testa).
- **Valor da informação** (AIMA 16.6): qual medida seguinte reduz mais a
  incerteza sobre a decisão de sintetizar/testar. É o critério para escolher
  *qual* propriedade medir em seguida.

## 5. Reprodutibilidade (o que o artigo precisa entregar)

- **Código, dados e seeds**: versão do dataset (hash), commit do código, seed,
  ambiente (lockfile), hardware. O **NeurIPS Paper Checklist** é o padrão
  mínimo: dados, código, detalhes experimentais, seeds, compute.
- **Split congelado** e commitado (não regerado a cada execução).
- **Log estruturado** de cada execução (o projeto já exige JSON Lines com
  heartbeat e contadores).
- **Baselines reproduzíveis** nos mesmos splits.
- **Números negativos**: reportar o que não funcionou (o gate já registra
  "Allen–Dynes não calculável" em vez de omitir).

## 6. Gate de pré-publicação (checklist)

Antes de submeter, todas as caixas:

**Estatística**
- [ ] Protocolo pré-registrado e commitado antes do treino
- [ ] Split congelado, por família e por material
- [ ] Família holdout nunca vista no treino
- [ ] Baselines (Allen–Dynes, só-composição, GBM) nos mesmos splits
- [ ] Teste de permutação: métrica cai ao acaso
- [ ] Ablação de missingness
- [ ] FDR controlado (AuditMatML ou equivalente) na lista de candidatos
- [ ] Cobertura calibrada e ECE dos intervalos
- [ ] Correção de múltiplas comparações

**Computacional**
- [ ] ΔH < 0,3 eV/atom (ou critério declarado)
- [ ] Fônons sem frequências imaginárias
- [ ] Fases competidoras checadas
- [ ] Ordem magnética e spin-órbita considerados
- [ ] Convergência e funcional alternativo
- [ ] Critério validado contra compostos já sintetizados
- [ ] Barra de erro de DFT (VVUQ)

**Experimental**
- [ ] Síntese + XRD batendo com a estrutura prevista
- [ ] Resistividade (4 pontas) com queda a zero
- [ ] Susceptibilidade (Meissner)
- [ ] Calor específico (salto em Tc)
- [ ] Campo magnético e/ou pressão
- [ ] Reprodução por amostra/grupo independente

**Causal (se a afirmação for sobre parâmetro)**
- [ ] Grafo causal explícito e confundidores nomeados
- [ ] Critério back-door
- [ ] Intervenção (dopagem/pressão) testada
- [ ] Predição em família não vista

**Reprodutibilidade**
- [ ] Código, dados (hash), seed, ambiente, hardware
- [ ] Split congelado commitado
- [ ] Logs de execução
- [ ] Números negativos reportados

## 7. O que conta como avanço científico real neste projeto

Em ordem de força da evidência:

1. **Supercondutor novo sintetizado e medido** — o mais forte, e o mais caro.
   Exige o bloco experimental inteiro.
2. **Parâmetro físico com poder preditivo fora da amostra** — mais barato, e
   ainda publicável se o ganho sobre Allen–Dynes e sobre o só-composição for
   real em família escondida. É a aposta natural do projeto.
3. **Método que prevê Tc melhor que o estado da arte** — precisa de benchmark
   público, split held-out e baselines; é o que o Matbench Discovery faz.
4. **Lista de candidatos com FDR controlado** — não é descoberta, é hipótese
   priorizada; publicável como recurso se o controle de erro for honesto.

A regra de ouro: **o nível de prova tem de acompanhar o nível da afirmação.**
Dizer "o modelo prevê" é nível 3; dizer "descobrimos um supercondutor" é nível
1 e exige síntese e medição.

## Fontes

Livros do catálogo (via `book_list`/`book_read`):

- Géron, *Hands-On Machine Learning* — cap. 2 (test set posto de lado, data
  snooping, viés de amostragem), cap. 3 (precisão/recall e ponto de operação),
  cap. 11 (regularização, overfitting).
- Russell & Norvig, *AIMA* — 13.5 (grafo causal, back-door, `do`-operator),
  16.6 (valor da informação), 19.4.1 (seleção de modelo contra validação
  held-out), 19.4.2 (maximizar utilidade, não acurácia), 21.5 (generalização).

Literatura (verificada por `web_search` em 2026-12-21):

- *Trustworthy materials discovery from machine learning at a fraction of the
  cost* (AuditMatML), arXiv 2612.20220 — https://arxiv.org/abs/2612.20220
  (controle de FDR por conformal, 1,27 M candidatos, campanha GNoME: 335
  cristais confirmados vs 21 do prior histórico, auditoria = 17% do compute).
- *An autonomous laboratory for the accelerated synthesis of inorganic
  materials* (A-Lab), Nature 2023 —
  https://www.nature.com/articles/s41586-023-06734-w (41 compostos de 58 alvos
  em 17 dias).
- Leeman et al., *Challenges in High-Throughput Inorganic Materials Prediction
  and Autonomous Synthesis*, PRX Energy 3, 011002 (2024) —
  https://doi.org/10.1103/PRXEnergy.3.011002 (crítica: "nenhum material novo
  foi descoberto"; desordem cristalográfica negligenciada).
- GNoME — 2,2 M estruturas, 384.781 estáveis —
  https://www.emergentmind.com/topics/gnome-material-database
- Matbench Discovery, critério de descoberta (hull convexo de referência fixo)
  — https://matbench-discovery.materialsproject.org/benchmarks/discovery ;
  Riebesell et al., Nature Machine Intelligence 7, 836–847 (2025).
- Protocolo de estabilidade de fônons (ΔH < 0,3 eV/atom, sem frequências
  imaginárias, benchmark com 189 compostos de Heusler) —
  https://www.matscisci.com/posts/validating-phonon-stability-in-highthroughput-material-screening-a-guide-for-accelerated-discovery
- Gibson et al., *Accelerating superconductor discovery through tempered deep
  learning of the electron-phonon spectral function*, npj Comput. Mater. 11, 7
  (2025) — https://doi.org/10.1038/s41524-024-01475-4
- Kaplan et al., *Deep learning-based superconductivity prediction and
  experimental tests*, Eur. Phys. J. Plus 140, 58 (2025) —
  https://doi.org/10.1007/s13360-024-05947-w
- ASME VVUQ (Verification, Validation and Uncertainty Quantification) —
  https://www.asme.org/codes-standards/publications-information/verification-validation-uncertainty
- NeurIPS Paper Checklist — https://neurips.cc/public/guides/PaperChecklist
- Pre-registration / registered reports — FORS Guide 09,
  https://doi.org/10.24449/FG-2020-00009
- *A deep learning approach to censored regression* (Tobit) —
  https://link.springer.com/article/10.1007/s10044-024-01216-9
