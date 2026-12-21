# Delta-SuperCon — plano (revisão 3)

## 1. Objetivo

Modelo two-tower auto-supervisionado, com marcador condicional, que aprende a
física de materiais supercondutores (convencionais e não convencionais) sem usar
a composição química como entrada da torre de física. Depois do pré-treino, um
fine-tune permite prever Tc e pressão e fazer a pergunta inversa (que perfil
físico tem um material com certo Tc).

Por que a torre de física não recebe composição: ela é uma **restrição de
desenho** para que o sinal aprendido venha das propriedades (DOS(E_F), λ,
ω_log, Debye, hull, banda, fônons) e não da identidade química. Sem isso o
modelo aprende "família X é supercondutora" e devolve como candidato qualquer
primo químico dos positivos. A restrição vale para a torre de física; o grafo
cristalino da torre de estrutura carrega elementos por construção, e é por isso
que o controle só-composição (§7) é obrigatório.

## 2. Entradas

- **Torre 1, estrutura**: grafo do cristal (GNN, como CGCNN ou ALIGNN).
  Pré-treino contrastivo intra-torre no estilo CrystalCLR, se quiser reforçá-la.
- **Torre 2, parâmetros físicos — sem composição**: DOS(E_F), λ (acoplamento
  elétron-fônon), ω_log, temperatura de Debye, energia acima do hull,
  características de banda, fônons e similares. **Nenhum derivado de composição**
  (fórmula, fração elementar, número atômico, contagens de elementos) entra aqui;
  a única composição visível ao modelo está implícita no grafo da torre 1.
- **Descritores extras para não convencionais**: dopagem, ordem magnética
  vizinha, nesting da superfície de Fermi, tipo de camada (planos CuO₂, FeAs).
- **Marcador de 3 estados**: "supercondutor", "não identificado",
  "não supercondutor confirmado".
- **Proibido na entrada**: qualquer consequência da supercondução (gap
  supercondutor, queda de resistividade, efeito Meissner).
- **Dados ausentes**: um token separado de "ausente" e a loss só onde há valor
  real. Ausente não é o mesmo que mascarado.

### 2.1 Ausência de dados é informação (MNAR)

O padrão de ausência pode vazar o rótulo. Se λ, ω_log e DOS(E_F) só existem
para os convencionais (DFT em massa), o token "ausente" vira proxy de "não
convencional" e o modelo aprende o atalho em vez da física. Regras:

- avaliar também no subconjunto com **todas** as propriedades presentes e
  reportar a métrica nos dois regimes (completo e esparso);
- reportar a taxa de ausência por família e por estado do marcador;
- teste de ablação: zerar/trocar o padrão de missingness e ver quanto o score
  muda (se muda muito, o atalho é o missingness);
- nunca inferir valor ausente por imputação dependente do rótulo.

### 2.2 Proveniência e duplicatas

Materials Project, Alexandria, AFLOW e SuperCon vêm de versões diferentes, com
polimorfos do mesmo composto e re-cálculos ao longo do tempo. Guardar hash e
versão de cada fonte (no Hugging Face), deduplicar por identidade de material
(não por fórmula), e fazer o split por id de material e por família — nunca por
linha (§7).

## 3. Tratamento de Tc e pressão

- **Sempre em par**: são mascarados e revelados juntos, tanto na fase 1 quanto
  na 2, porque um sem o outro é contraditório (hidretos).
- **Tc**: em log(Tc).
- **Pressão**: log(1 + P), em GPa, para não quebrar em pressão ambiente. Use um
  token distinto para "pressão ambiente" e para "pressão ausente".
- **Não supercondutores confirmados**: nunca Tc = 0 (quebra o log e ensina falso
  negativo). Trata-se como dado censurado: sabe-se que Tc está abaixo do mínimo
  medido (por exemplo, sem transição até 2 K), e a loss usa a probabilidade de
  Tc estar abaixo desse limite.
  **O limite é por amostra**: "sem transição até 2 K" e "até 0,3 K" são
  informações diferentes. Guardar L por material e usar
  loss = −log Φ((log L − μ(x)) / σ(x)) na cabeça de Tc. Um L global joga fora o
  sinal e enfraquece a discriminação perto do limiar.
- **"Não identificado"**: sem Tc, sem entrar na loss de Tc. É dado não rotulado,
  não negativo.

## 4. Fase 1: pré-treino auto-supervisionado

- **Máscara aleatória de propriedades**: a máscara só esconde informação
  verdadeira, não injeta ruído. Taxas variáveis (incluindo máscaras leves) e,
  no estilo BERT, às vezes substitua ou mantenha o valor, para o modelo não
  depender do token de máscara.
- **Tc e pressão**: mascarados aleatoriamente e em par, como qualquer outra
  propriedade (só entram na loss nos materiais que têm valor medido).
- **Alinhamento entre torres**: loss contrastiva ligando a estrutura aos
  parâmetros físicos do mesmo material.
- **Dropout do marcador**: esconder aleatoriamente, no estilo classifier-free
  guidance, para impedir que o modelo decore compostos ou características.
- **Incerteza**: loss com variância prevista (NLL gaussiana heterocedástica),
  para o modelo poder dizer "não sei" e para propriedades ruidosas não
  dominarem o gradiente. **Dois cuidados**:
  - piso em σ (e clipping de log σ): sem isso a NLL é minimizada inflando σ sem
    aprender nada;
  - a variância prevista cobre incerteza **aleatória** (ruído). Descoberta exige
    incerteza **epistêmica** — obter por ensemble de modelos ou MC-dropout, e
    medir cobertura calibrada (fração dos valores reais dentro do intervalo
    previsto) antes de usar σ como confiança.
- **Baseline físico obrigatório**: a fórmula de Allen–Dynes
  Tc = (f₁ f₂ ω_log / 1.20) · exp(−1.04(1+λ) / (λ − μ*(1+0.62λ)))
  calculada com os mesmos (λ, ω_log, Θ_D) é o piso de qualquer modelo. Reportar
  o MAPE dela com μ* = 0.10 e 0.13. Se a rede só empata com a fórmula, o ganho
  veio de reaprender a fórmula, não de física nova; e se Tc vem de uma fonte e
  (λ, ω_log) de outra (DFT), validar o mismatch de fonte antes de concluir.
- **Dados**: Materials Project, Alexandria, AFLOW etc. para o pré-treino;
  SuperCon como fonte dos positivos.

## 5. Fase 2: fine-tune com dois modos

Em cada exemplo, o par (Tc, pressão) é escondido ou visível junto.

- **Modo previsão**: o par fica escondido e vira alvo. O modelo prevê Tc e
  pressão a partir de estrutura e propriedades. O marcador também fica escondido
  (ou com dropout alto), senão ele vaza o alvo ("supercondutor" implica Tc > 0,
  "não supercondutor confirmado" implica sem Tc).
- **Modo condição**: o par fica visível, e o alvo passa a ser o perfil físico.
  Responde "que propriedades teria um material com Tc alto e pressão baixa?".
  Aqui não há vazamento **desde que o conjunto de entrada e o conjunto de alvo
  sejam disjuntos**: listar explicitamente quais propriedades entram como
  condição e quais são previstas (as previstas são mascaradas na entrada).
- **Loss principal**: NLL gaussiana sobre log(Tc). Quantis só se a distribuição
  for muito assimétrica ou multimodal, e nesse caso use cabeças de quantis ou
  mistura gaussiana; as duas juntas são redundantes.
- **Estabilidade**: comece congelando as torres e treinando só a cabeça de Tc e
  pressão. Depois descongele com learning rate baixo. Mantenha as losses da
  fase 1 com peso menor, para não esquecer a física aprendida.

## 6. Uso depois do treino

- **Score de "cara de supercondutor"**: diferença de verossimilhança (ou de
  reconstrução das propriedades) entre marcador ligado e desligado. Quem fica
  muito mais provável com o marcador ligado é candidato. **Normalizar o score**
  pela incerteza e comparar contra o score de um modelo treinado sem marcador
  (§7); sem isso o score pode estar medindo distância da distribuição de treino
  (OOD) e não física.
- **Perfil esperado**: com o marcador ligado, o modelo prevê o que um
  supercondutor com aquela estrutura deveria ter (DOS, λ, ω_log). Vira hipótese
  para DFT — e o critério para escolher *qual* propriedade medir em seguida é o
  valor da informação: o ganho esperado de utilidade daquela medida sobre a
  decisão de sintetizar/testar (AIMA 16.6).
- **Pergunta inversa**: pelo modo condição.
- **Análise do espaço latente**: projetar embeddings (UMAP, clusterização) e
  ver onde caem os supercondutores conhecidos, usados só como teste.

## 7. Validação

**Protocolo fixado antes de treinar.** Métricas, splits e baselines são
definidos antes de olhar resultado; qualquer escolha feita depois é seleção em
dados de teste (AIMA 19.4.1 — a escolha de modelo é contra validação *held-out*,
não contra o próprio desenho).

- **Métricas** (positivo raro, custo assimétrico: um falso positivo custa DFT,
  um falso negativo custa uma descoberta): PR-AUC; precisão@K e recall@K por
  família; erro em log(Tc) (MAPE no espaço log); cobertura calibrada dos
  intervalos e ECE. O ponto de operação do tradeoff precisão/recall é escolhido
  pelo custo, não por default (Hands-On ML, cap. 3; AIMA 19.4.2 — maximizar
  utilidade, não acurácia).
- **Splits**: por família inteira e por id de material; nunca por linha. Split
  por proveniência também (treinar em MP, testar em Alexandria) para medir
  quanto é mentalidade de fonte.
- **Famílias escondidas**: esconda famílias inteiras de supercondutores
  conhecidos (por exemplo, todos os pnictídeos), com marcador "não
  identificado", e veja se o score os recupera.
- **Sem marcador**: compare com o mesmo modelo treinado sem ele. Se não houver
  diferença, o marcador não acrescenta nada.
- **Do zero**: compare o fine-tune com o mesmo modelo treinado só com Tc, sem
  pré-treino. Se não ganhar em famílias escondidas, o pré-treino não ajudou.
- **Linear probe**: classificador linear sobre embeddings congelados para "é
  supercondutor?", validado por família. Complementar com PU learning
  (conhecidos são positivos, o resto é não rotulado).
- **Controle só-composição (obrigatório)**: o mesmo teste com embeddings de
  pré-treino só composicional (fração elementar). É esse controle que sustenta
  a alegação de que a torre de física acrescenta algo além de "família
  química". Reportar também o probe de composição sobre o embedding da torre de
  física: se ele reconstrói a fórmula, o modelo ainda está lendo química.
- **Vizinhos óbvios**: confira se os melhores candidatos não são só variações
  químicas triviais dos positivos (distância de composição ao positivo mais
  próximo, e o candidato continua bom depois de removê-lo do treino?).
- **Regime esparso vs completo**: métrica separada para o subconjunto com todas
  as propriedades presentes e para o esparso (ver §2.1).
- **Ablação de missingness**: ver o efeito de trocar o padrão de ausência.

## 8. Causalidade e limites

- **O objetivo é causal, o modelo é correlacional.** Prever o efeito de uma
  intervenção (dopar, aplicar pressão, mudar a estrutura) exige modelo causal:
  o operador do (fazer) e o critério back-door (AIMA 13.5.1/13.5.2). O plano
  atual só mede associação. Maturidade aqui é: (a) escrever o grafo causal
  candidato — composição → λ, ω_log; pressão → ω_log, λ; estrutura → banda,
  DOS; (b) nomear os confundidores (ex.: tamanho da célula, massa atômica,
  classe do material); (c) tratar qualquer "intervenção no espaço latente" como
  exploração, não como do-operator, até haver validação em DFT/experimento.
- **Cobertura de DFT**: os positivos com dados completos tendem a ser
  convencionais. Cupratos, níquelatos e outros não convencionais são dopados e
  fortemente correlacionados, e o DFT padrão os descreve mal. Para eles, os
  resultados dependem de descritores extras e de poucos dados.
- **Ruído do DFT**: λ e ω_log variam com funcional e convergência. Vale checar
  consistência entre fontes.
- **Melhor encaixe**: supercondutores por fônons, onde as propriedades
  escolhidas têm relação causal com o Tc.

## 9. Ordem de execução

1. **Dados**: baixar e versionar MP/Alexandria/AFLOW/SuperCon no Hugging Face;
   tabela canônica com id de material, família, proveniência e limites de
   censura L por amostra.
2. **Baseline tabular** (escalares físicos + GBM) e **Allen–Dynes** com μ* =
   0.10/0.13 — o piso numérico que qualquer rede tem de bater em família
   escondida.
3. **Baseline só-composição** (fração elementar) — o controle que a torre de
   física precisa superar.
4. **Torre 2 sozinha** (MLP sobre os escalares, sem composição): já supera o
   basal de composição? Se não, o problema é o descritor, não a arquitetura.
5. **Torre 1 + alinhamento contrastivo** e depois o two-tower completo.
6. **Fase 2** (congelar torres, cabeça de Tc/pressão, depois descongelar).
7. **Análise de espaço latente e candidatos** com validação em DFT.

Treino no Kaggle (notebooks com GPU/TPU), pré-treino pesado no Kaggle; inferência
local e, se a máquina não suportar, no Google Colab via Playwright (manual).

## Fontes

- Géron, *Hands-On Machine Learning* — cap. 2 (viés de amostragem, imputação
  só no treino), cap. 3 (precisão/recall e ponto de operação), cap. 11
  (regularização), cap. 15 (autoencoders, pré-treino não supervisionado).
- Russell & Norvig, *AIMA* — 13.5 (grafo causal e confundidores), 19.4.1
  (seleção de modelo contra validação held-out), 19.4.2 (maximizar utilidade,
  não acurácia), 21.5 (generalização), 16.6 (valor da informação).
- Xie & Grossman, CGCNN, Phys. Rev. Lett. 120, 145301 (2018) —
  https://arxiv.org/abs/1710.10324
- Choudhary & DeCost, ALIGNN, npj Comput. Mater. 7, 185 (2021) —
  https://atomgptlab.github.io/alignn/
- Magar et al., Crystal Twins, npj Comput. Mater. 8, 231 (2022) —
  https://arxiv.org/abs/2205.01893
- SPMat, Commun. Mater. (2025) — https://arxiv.org/abs/2504.20112
- Riebesell et al., Matbench Discovery, Nature Machine Intelligence 7,
  836–847 (2025) — https://matbench-discovery.materialsproject.org/
- Allen & Dynes, *Transition temperature of strong-coupled superconductors
  reanalyzed*, Phys. Rev. B 12, 905 (1975) — fórmula de Allen–Dynes
  (https://doi.org/10.1103/PhysRevB.12.905)
- Estado dos dados e decisões de arquitetura: `data/processed/audit.json`,
  `docs/ARCHITECTURE.md`, `docs/PIPELINE.md`.
