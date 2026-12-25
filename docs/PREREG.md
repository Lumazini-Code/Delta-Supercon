# PREREG — pré-registro do experimento de arquitetura

**Versão:** 1.0
**Data:** 2026-12-21
**Status:** congelado antes do primeiro treino
**Commit do repositório:** `90eeace1722c6e3d621f2fcabd4cfb41eafcc0d9f324c3feecec349f8f24fe7d`
**Dataset:** `data/processed/canonical.parquet`
  sha256 `d65a046e1ef1e34cc1053faa1870a6544f83af463ab234eeebfe03b18228eb2c`
**Auditoria:** `data/processed/audit.json`
  sha256 `a75cee74812b0b92cbebad3624e5bdbe839f872e734adf5641cdc64b1d44f5b8`

Este arquivo é o protocolo escrito **antes** de rodar o primeiro treino. Tudo o
que está aqui é confirmatório; qualquer análise fora daqui é exploratória e
será marcada como tal no relato. Mudanças depois do congelamento vão para a
seção "Desvios", com data e motivo.

## 1. Pergunta e hipóteses

**Pergunta primária:** qual encoder de estrutura prevê melhor Tc — um CGCNN
treinado do zero ou um MACE-MP-0 congelado — nas mesmas cabeças e nos mesmos
splits?

**H1 (primária).** O MACE-MP-0 congelado tem MAPE menor em `log(Tc)` que o
CGCNN do zero no conjunto de teste com estrutura.

**H2 (secundária).** O MACE-MP-0 congelado tem PR-AUC maior na detecção de
alta-Tc (Tc ≥ 77 K) no teste não-holdout.

**H3 (secundária).** O MACE-MP-0 congelado generaliza melhor para a família
escondida (`heavy_fermion`), medida por MAPE em `log(Tc)`.

**H4 (nula, a que se quer rejeitar).** Os dois encoders empatam; a diferença
observada é ruído.

**Exploratório (não confirmatório):** análise do espaço latente, UMAP,
clusterização, perfil físico previsto com o marcador ligado, pergunta inversa.
Nada disso entra no critério de sucesso.

## 2. Dados

Estado congelado do dataset (execução de 2026-12-21, `audit.json`):

| | total | train | val | test |
|---|---|---|---|---|
| linhas | 18.470 | 13.847 | 1.730 | 2.893 |
| com Tc | 15.905 | 11.940 | 1.512 | 2.453 |
| com estrutura (CIF) | 5.759 | 4.288 | 524 | 947 |
| superconductor | 14.069 | 10.613 | 1.352 | 2.104 |
| confirmed_non_sc | 1.495 | 1.078 | 126 | 291 |
| unidentified | 2.906 | 2.156 | 252 | 498 |

Famílias no teste: `heavy_fermion` 1.163 (toda a família, holdout),
`other` 748, `cuprate` 674, `ferrite` 178, `oxide` 73, `carbon` 30,
`chevrel` 27.

**Subconjunto da comparação de encoders:** as 947 linhas de teste com
estrutura (todas têm Tc). Delas, 429 são `heavy_fermion` (holdout) e 518 são
das demais famílias.

**Alta-Tc (Tc ≥ 77 K) no teste:** 155 positivos, todos fora do holdout
(`heavy_fermion` tem 0). O teste não-holdout tem 1.730 linhas e 1.325
supercondutores.

**Splits:** gerados por `scripts/data/build_dataset.py` com `--seed 42`,
estratificados por família e por material, com `heavy_fermion` inteira no
teste. O split é determinístico dado o dataset e a seed, mas **ainda não está
congelado em arquivo** — ver §7 (pré-requisitos).

**Proibições de entrada (herdadas do docs/PROJECT.md §2):** nenhuma consequência da
supercondução (gap supercondutor, Meissner, Hc1/Hc2, queda de resistividade);
nenhum derivado de composição na torre de física; `Tc_supercon` do JARVIS não
é rótulo.

## 3. Modelos comparados

Os dois encoders recebem a **mesma** estrutura (CIF) e as **mesmas** cabeças.
Só o encoder muda.

| | A. CGCNN do zero | C. MACE-MP-0 congelado |
|---|---|---|
| encoder | CGCNN, `atom_fea_len=64`, `n_conv=3`, `h_fea_len=128` | MACE-MP-0, pesos congelados |
| treino do encoder | do zero, no split de treino | nenhum (congelado) |
| cabeças | idênticas nos dois | idênticas nos dois |

**Cabeças (iguais nos dois):**

- **Tc**: `log(Tc)` com loss censurada `−log Φ((log L − μ)/σ)` para
  `confirmed_non_sc`, `L` por amostra (`Tc_censoring_L`). `unidentified`
  não entra na loss de Tc. Nunca Tc = 0.
- **Alta-Tc**: binária, Tc ≥ 77 K.
- **Auxiliares DFT**: `band_gap`, `e_above_hull`, `formation_energy`,
  `debye_T`, `bulk_modulus`, `shear_modulus`, `eps_static`, `magmom`,
  cada uma com NLL gaussiana heteroscedástica (piso em σ, clipping de log σ).
- **Classificação**: `label_state` (3 classes), com peso por família.

**Pesos entre tarefas:** incerteza de Kendall & Gal
(`Σ (1/2σ²)L_task + log σ`).

**Ensemble:** 5 modelos por encoder (sementes diferentes), para incerteza
epistêmica.

**Não entra nesta comparação:** o two-tower contrastivo (torre de física vazia:
`lambda`, `omega_log`, `DOS_EF` 100% ausentes), a classificação por faixa de
Tc como alvo principal (decidido em `docs/ARCHITECTURE.md` §8), e SSL como
fase principal.

## 4. Métrica primária e critério de sucesso

**Métrica primária:** MAPE em `log(Tc)` no subconjunto de teste com estrutura
(n = 947), calculada só nas linhas com Tc observado (não censurado).

**Critério de sucesso (declarado antes):** o encoder vencedor é o que tiver
MAPE menor na métrica primária, **e** a diferença tem de ter intervalo de
confiança de 95% (bootstrap pareado, 10.000 reamostragens, mesma seed) que
exclui zero. Se o IC incluir zero, o resultado é **empate** — e o relato diz
empate, não "tendência".

**Métricas secundárias (reportadas, não usadas para escolher):**

- PR-AUC de alta-Tc (Tc ≥ 77 K) no teste não-holdout (n = 1.730, 155
  positivos).
- MAPE em `log(Tc)` na família holdout `heavy_fermion` (n = 429 com
  estrutura).
- Precisão@K e recall@K por família (K = 10, 50, 100).
- Cobertura calibrada dos intervalos e ECE.
- MAE em K (para comparar com o baseline de composição, que está em K).

**Métrica de desempate:** se a métrica primária empatar, decide o PR-AUC de
alta-Tc; se ainda empatar, decide o MAPE na família holdout.

## 5. Baselines obrigatórios

Todos nos mesmos splits, com os mesmos dados de teste:

1. **Só-composição** (fração elementar): o controle que a torre de física
   precisa superar. O gate já reporta MAE 16,686 K no teste (n = 2.453); o
   MAPE em `log(Tc)` desse baseline **ainda não foi calculado** — ver §7.
2. **Tabular GBM** sobre os escalares DFT esparsos (sem estrutura).
3. **Allen–Dynes** com μ* = 0,10 e 0,13 — **não calculável** hoje:
   `lambda` e `omega_log` estão 100% ausentes. O gate registra
   `"nao calculavel"` em vez de inventar número. Se λ/ω_log forem obtidos
   depois, este baseline entra.
4. **Maioria por família** (para a classificação de alta-Tc): baseline trivial
   que qualquer modelo tem de bater.

## 6. Plano de análise estatística

- **Teste de permutação:** embaralhar os rótulos de Tc, repetir o pipeline
  inteiro (mesmos splits, mesmas cabeças), 100 permutações. A métrica tem de
  cair para o nível do acaso. Se não cair, há vazamento e o experimento para.
- **Bootstrap pareado** para o IC 95% da diferença entre encoders.
- **Correção de múltiplas comparações:** as 3 hipóteses secundárias são
  corrigidas por Benjamini–Hochberg (FDR 5%). A hipótese primária não é
  corrigida (é uma só, pré-declarada).
- **Ablação de missingness:** trocar o padrão de ausência das propriedades
  DFT e medir quanto o score muda. Se mudar muito, o atalho é o missingness.
- **Regime esparso vs completo:** métrica separada para o subconjunto com todas
  as propriedades presentes e para o esparso.
- **FDR na lista de candidatos:** se o modelo for usado para ranquear
  candidatos, o controle de FDR (AuditMatML ou equivalente) é obrigatório antes
  de chamar qualquer coisa de "descoberta" (`docs/VALIDATION.md` §1.2).

## 7. Pré-requisitos (fazer antes do primeiro treino)

- [ ] **Congelar o split em arquivo** (`data/processed/split.json` com
      `material_id → split`) e commitar. Hoje o split é regerado a cada
      execução com seed 42; a decisão 6 do `ARCHITECTURE.md` pede o arquivo.
- [ ] **Calcular o MAPE em `log(Tc)` do baseline só-composição** (o gate só
      tem MAE em K).
- [ ] **Calcular o baseline "maioria por família"** para alta-Tc.
- [ ] **Congelar este arquivo** com o hash do commit e do dataset (preencher
      no topo) e não editar mais — mudanças vão para "Desvios".

## 8. O que falsificaria a hipótese

- **H1 falsificada:** CGCNN do zero tem MAPE menor, com IC 95% excluindo zero.
- **H1 não sustentada:** IC 95% da diferença inclui zero (empate).
- **H2 falsificada:** PR-AUC de alta-Tc do CGCNN é maior.
- **H3 falsificada:** MAPE na família holdout do CGCNN é menor.
- **Sinal de vazamento:** teste de permutação não cai ao acaso, ou o modelo
  reconstrói a fórmula a partir do embedding da torre de física (probe de
  composição), ou os melhores candidatos são variações químicas triviais dos
  positivos.
- **Sinal de atalho de missingness:** a ablação muda o score em mais de X
  (limiar a declarar antes de rodar; hoje não há número — é uma decisão em
  aberto).

## 9. Desvios

Preencher somente depois do congelamento. Cada linha: data, o que mudou, por
quê, e se o resultado foi afetado.

| data | desvio | motivo | afeta o resultado? |
|---|---|---|---|
| 2026-12-22 | **O dataset mudou de escala**: de 18.470 linhas (execução local de 2026-12-21) para **3.723.512** (canonical no Hub, 13 fontes, gate 4/4). Os números da §2 estão congelados na execução antiga e **não valem mais**. | O pipeline passou a rodar em HF Jobs e o canonical foi reconstruído com 13 fontes (Alexandria 2,6 M, GNoME 520 mil, OQMD 455 mil, MP dump 108 mil, COD 4.267, ...). | **Sim** — todos os n do §2, os splits e as contagens por família mudaram. O pré-registro precisa ser refeito sobre o dataset novo antes do primeiro treino. |
| 2026-12-22 | Nova família `organic` (9.739 linhas) e coluna `is_organic`; 6.145 linhas mudaram de família (oxide/other/carbon → organic). | O `infer_family` classificava qualquer fórmula com O como `oxide`, pegando 2.112 orgânicos. | Sim — muda a estratificação por família e o holdout. |
| 2026-12-24 | **O dataset passou a 24 fontes e 4.102.672 linhas**, `Tc_K = 0` anulado (3.848 linhas; `tc_stats` 21.716 → 17.868, média 26,9 → 32,8 K). Criado `Delta-Supercon-distilled` (1.088 linhas com as 12 propriedades completas). | Merge `6b2d8feb`; novas fontes scdb, htsc2025, cerqueira_hydride; correção do zero em `finalize_part`/`merge_datasets`. | Sim — todos os n do §2 são de 2026-12-22 e não valem mais; o regime completo tem 1.088 linhas (18 sc no teste). |
| 2026-12-24 | **O limiar X do atalho de missingness (§8) foi parcialmente medido**: a AUC só com os 12 bits de ausência é 0,960 no dataset inteiro e 0,707 em n_props ≥ 9; só com `n_props` é 0,874 / 0,627. | `scripts/analysis/measure_shortcut.py`. | Ainda não — o X da ablação continua a declarar; este é o teto do atalho, não a ablação. |

## 10. Reprodutibilidade

- Código: commit `90eeace` (este arquivo entra no commit seguinte).
- Dataset: `canonical.parquet` sha256 `d65a046e…`.
- Seed: 42 (split), sementes do ensemble a declarar por modelo.
- Ambiente: `uv run --with pandas --with pyarrow --with pymatgen` (versões no
  lockfile a criar).
- Hardware: Kaggle (GPU/TPU) para treino; local para auditoria.
- Logs: JSON Lines em `logs/` com heartbeat e contadores (regra do AGENTS.md).


## 11. Anexo A — pré-treino multi-tarefa nos rótulos DFT (2026-12-25)

**Motivo.** As medições do regime completo (`docs/DATASETS.md` §0.3.2–0.3.5)
mostraram que o gargalo não é feature de estrutura nem volume de linhas de Tc:
a curva de aprendizado platôa em n≈60 supercondutores (MAE RF 0,857 vs baseline
0,998, depois estaciona); o MACE-MP-0 congelado não bate as 12 propriedades
(MAE 0,932 vs 0,893) e somado piora (0,907); composição não acrescenta nada
(0,990); Allen–Dynes só funciona no domínio λ>0,4 e com par de mesma fonte
(n=188). O que existe em volume são rótulos DFT: **3,7 M linhas com CIF e ≥1
tarefa**. Géron, *Hands-On ML* cap. 11 ("Pretraining on an Auxiliary Task") e
o SPMat (`ARCHITECTURE.md` §1: pré-treino supervisionado supera SSL em todas as
propriedades) apontam pré-treinar nesse volume e transferir.

**H5 (hipótese deste anexo).** Um CGCNN pré-treinado multi-tarefa nos rótulos
DFT tem MAE menor em `log(Tc)` (5-fold CV nos 161 supercondutores do
`Delta-Supercon-distilled`) que o mesmo CGCNN **do zero**, mesma arquitetura,
mesmas épocas.

**Dados (medidos em 2026-12-25, canonical do merge `6b2dbca1`, 4.102.672
linhas, 4.086.187 com CIF):**

| tarefa auxiliar | linhas com valor | dentro do CIF |
|---|---:|---:|
| `e_above_hull` | 3.712.087 | 3.712.087 |
| `formation_energy` | 3.709.902 | 3.709.902 |
| `band_gap` | 3.364.509 | 3.364.509 |
| `magmom` | 3.008.393 | 3.008.393 |
| `debye_T` | 16.003 | 15.966 |

Subconjunto de pré-treino: **3.713.400 linhas com CIF e ≥1 tarefa** (train
2.018.269 · val 252.368 · test 1.442.763); 2.991.303 têm as 4 tarefas
principais, 354.003 três, 352.262 duas, 15.820 cinco. Famílias: other 2.007.763,
heavy_fermion 1.190.499, oxide 278.145, hydride 168.576, carbon 27.513,
cuprate 18.591, ferrite 8.730, chevrel 7.461, organic 6.122. Destes, 4.589 são
supercondutores.

**Split:** o `split` do canonical, congelado (mesmos `material_id`). Nenhuma
linha muda de lado.

**Proibido na entrada (herdado do §3):** `Tc_K`, `label_state`, qualquer
consequência da supercondução, composição como feature explícita e
`missingness_mask`.

**Arquitetura.** CGCNN do zero: `atom_fea_len=64`, `n_conv=3`,
`h_fea_len=128` (~1–2 M parâmetros). Cabeças: `band_gap`, `e_above_hull`,
`formation_energy`, `magmom`; `debye_T` opcional (n=15.966). Cada cabeça com
**NLL gaussiana heteroscedástica** (prevê μ e log σ), piso em σ = 1e-3 e
clipping log σ ∈ [−6, 3]. Pesos entre tarefas por incerteza (Kendall & Gal:
Σ (1/2σ²)L + log σ). Loss **mascarada por tarefa**: só treina onde há valor
real; nunca imputar (§2.1 do PROJECT).

**Métricas do pré-treino:** MAE por tarefa no val, contra o benchmark de prever
a média do treino de cada tarefa.

**Fine-tune (fase 2):** cabeça de Tc em `log(Tc)`, loss censurada para
`confirmed_non_sc` (`−log Φ((log L − μ)/σ)`, L por amostra) e `unidentified`
fora da loss. Avaliação primária: MAE em `log(Tc)` por 5-fold CV nos 161
supercondutores do `Delta-Supercon-distilled`; secundária: teste com CIF do
canonical.

**Critério de sucesso (declarado antes):** H5 confirmada só se o IC 95% do
bootstrap pareado (10.000 reamostragens, seed 42) da diferença de MAE excluir
zero **e** o ganho sobreviver ao nulo de permutação (rótulos embaralhados → o
MAE tem de voltar ao baseline). Se o IC incluir zero, o resultado é empate.

**Hardware e escopo.** Kaggle T4 (kernel) se tiver internet; senão HF Jobs
`t4-small` (US$ 0,40/h); local (CPU) só com subamostra. Piloto de **50 mil
estruturas** para validar o pipeline antes da escala total.


### Anexo A — resultado do piloto (2026-12-25)

Piloto de 50.001 estruturas (16.667 por split), CGCNN enxuto (atom 64, 3
conv, 128), 4 cabeças NLL heteroscedásticas, 5 épocas, T4 (`t4-small`, HF Job
`6b2dda2fb24e6835cb668444`, 225 s). Alvos z-score por tarefa; MAE na val,
desnormalizada, contra o baseline de prever a média do treino:

| época | train_loss | band_gap | e_above_hull | formation_energy | magmom |
|---:|---:|---:|---:|---:|---:|
| 0 | 0,3654 | 0,2675 | 0,4901 | 32,22 | 1,509 |
| 1 | 0,0450 | 0,2542 | 0,4828 | 31,62 | 1,599 |
| 2 | −0,0241 | 0,2658 | 0,4713 | 30,72 | 1,790 |
| 3 | −0,0581 | 0,2624 | 0,5470 | 29,07 | 1,634 |
| 4 | −0,0912 | 0,2822 | 0,3829 | 30,15 | 1,562 |
| **baseline** | — | 0,3178 | 0,5054 | 33,37 | 1,811 |

**Leitura**: o pipeline funciona e as 4 tarefas batem o baseline em 5 épocas
(band_gap −11%, e_above_hull −24% no melhor epoch, formation_energy −13%,
magmom −14%). A variância entre épocas é grande (e_above_hull oscila 0,38–0,55;
magmom 1,51–1,79) — sinal de que o modelo ainda não convergiu e que a seleção
de época precisa de early stopping pela val, não da última época. Próximo passo:
escala total (3,7 M) com early stopping e depois o fine-tune da cabeça de Tc.

## Fontes

- Pré-registro / registered reports — FORS Guide 09,
  https://doi.org/10.24449/FG-2020-00009
- Center for Open Science, distinção confirmatório vs exploratório —
  https://www.cos.io/initiatives/prereg
- OSF Registrations & Preregistrations —
  https://help.osf.io/article/330-welcome-to-registrations
- NeurIPS Paper Checklist — https://neurips.cc/public/guides/PaperChecklist
- Géron, *Hands-On Machine Learning* — cap. 2 (test set posto de lado, data
  snooping), cap. 3 (precisão/recall e ponto de operação).
- Russell & Norvig, *AIMA* — 19.4.1 (seleção de modelo contra validação
  held-out), 19.4.2 (maximizar utilidade, não acurácia).
- AuditMatML (controle de FDR) — https://arxiv.org/abs/2612.20220
- Decisões de arquitetura e alvos: `docs/ARCHITECTURE.md` §8.
- Checklist de validação: `docs/VALIDATION.md` §6.
- Números do dataset: `data/processed/audit.json` (execução de 2026-12-21).
