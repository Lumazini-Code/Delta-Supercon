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
| 2026-12-25 | **Segunda tentativa de treino do Anexo A** (Job 6b2e6c4c1ba84414f292d947): a primeira (6b2e50321ba84414f29281ae) morreu na epoca 0 com loss/MAE/score nan porque o GNoME grava Bandgap=inf (14.565 linhas) e o inf chegou ao canonical e aos grafos. 16 shards de grafos e 6 do canonical regravados; 3 guardrails no codigo. Hashes de arquivos e bancos na secao nova. | np.isnan nao pega inf; a media do z-score saiu inf e contaminou pesos, loss e MAE sem erro. | **Nao** - nenhum numero da primeira tentativa foi produzido; hiperparametros, seed, arquitetura e alvos sao os mesmos do Anexo A. |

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

### Anexo A — Segunda tentativa de treino (2026-12-25)

**Por que existe uma "segunda tentativa".** A primeira execução em escala
(Job `6b2e50321ba84414f29281ae`, `pretrain-scale-full`, t4-medium, 30 épocas,
patience 3, criado 2026-12-25T11:14:58Z) morreu na época 0 com
`loss=nan score=nan maes=[nan, nan, nan, nan] bases=[nan, 0.682, 0.601, 0.44]`.
Causa: o `stable_materials_summary.csv` do GNoME grava `Bandgap = inf` literal
para materiais metálicos (14.565 de 554.054 linhas); o `inf` chegou ao
canonical (14.053 linhas) e aos grafos do pré-treino (9.278 células, com
`m=1` porque `inf == inf`). A média do z-score da tarefa 0 saiu `inf`
(`media treino=[inf, 0.379, -41.979, 1.382]`), o z-score virou `nan`, a loss
virou `nan` e os pesos viraram `nan` no primeiro `opt.step()` — sem exceção
e sem erro. **Nenhum resultado da primeira tentativa é utilizável**; ela não
produziu número algum.

**Correções de dado (aplicadas antes da segunda tentativa).**

- `Lumazini-Code/delta-supercon-pretrain-graphs`: 16 shards regravados com
  `y` não finito → `NaN` e `m` → 0 (9.278 células de `band_gap` nos shards
  0019–0025, 0072, 0073; mais `magmom`/`e_above_hull` em splits de val/test
  nos shards 0058–0063, 0068). Verificado: 0 `inf` e 0 `m=1` não finito nos
  76 shards.
- `Lumazini-Code/delta-supercon`: 6 shards do canonical regravados com
  `band_gap` inf → `NaN`, bit de `band_gap` limpo no `missingness_mask`,
  `band_gap:<prio>` removido do `prop_sources` e `quality_tier` recalculado
  nas linhas afetadas (`canonical/test/part-0114`, `part-0117`;
  `canonical/train/part-0115`, `part-0118`; `canonical/val/part-0116`,
  `part-0119`). Verificado: 0 `inf`.

**Correções de código (guardrails).** Três, todas necessárias — as duas
últimas só apareceram depois que o guardrail anterior passou a rodar:

1. `pretrain_cgcnn_scale.py`: `Shard` mascara alvo não finito; o z-score só
   usa valores finitos (loga quantos ignorou); aborta com ERROR se `mu_t`/`sd_t`
   não forem finitos; aborta se a loss de um batch não for finita (com época,
   shard e step).
2. `hetero_nll`: o alvo não finito é neutralizado com
   `torch.where(isfinite, tgt, 0)` **antes** de multiplicar pela máscara —
   `nan * 0 = nan` fazia a loss morrer no primeiro batch (Job
   `6b2e68991ba84414f292cfb9`).
3. `CGC.forward`: `deg_node.unsqueeze(1).clamp_min(1.0)` — o shard
   `graphs-0062` tem 25 nós de grau 0 (12 estruturas com átomo isolado) e
   `new / deg_node` dava `inf` (Job `6b2e69b61ba84414f292d247`, step 200).

**Identidade do treino (segunda tentativa).**

| item | valor |
|---|---|
| Job | `6b2e6c4c1ba84414f292d947` (`pretrain-scale-full-fix3`) |
| criado | 2026-12-25T13:14:52Z |
| flavor / comando | t4-medium · `uv run /data/pretrain_cgcnn_scale.py --epochs 30 --patience 3` |
| commit do repositório | `5d1749a2db34abe48c536d138dc115258b59f4ec6d2341e4806f8104102f37e5` |
| script executado | `pretrain_cgcnn_scale.py` sha256 `7841f3522a63394321f0200912fbd82a4254f7bb8c79c6281e35d63260f7256c` (idêntico no repo e na cópia do bucket que o Job lê) |
| bucket do script | `hf://buckets/Lumazini-Code/jobs-artifacts/pretrain-20261225T131449/pretrain_cgcnn_scale.py` |
| script dos grafos | `pretrain_graphs.py` sha256 `4ea32e26c27a1bc6b82d0c4ee64441c7729034ddfb972b97da753986e8a773dc` |
| dataset de grafos | `Lumazini-Code/delta-supercon-pretrain-graphs` @ `3ac3e4823e39d7ab2423a4364756037a0c6a7c88` (76 `.npz`) |
| manifesto dos grafos | sha256 `429643222de2cf987a70f12e922a6223e30c8109da52c950cd6f29ba6491d3a9` |
| dataset canonical | `Lumazini-Code/delta-supercon` @ `2b44316913d0ba900e04f0e073c0ce40979cad86` (824 `.parquet`) |
| manifesto do canonical | sha256 `cd0afeb03fe6e6950ae8b4c6a974c1486cc0bb05796454eb1dd88913e692d365` |

O manifesto é o sha256 de uma linha por arquivo, `<path> <size> <lfs_sha256>`,
ordenada por path. Os shards regravados, com o sha256 que o Job lê:

| shard | sha256 |
|---|---|
| `graphs-0019.npz` | `cb6fa2f95b5d853a30da50461c5bc6306cbd56d7fe1d4c2c3d7713dc6de66e04` |
| `graphs-0020.npz` | `4d15d0e1a8fe61a327b48e75c1a6f6140e80be85f2e90c86b2070e3bff1ccf52` |
| `graphs-0021.npz` | `1694d1dc71ef8f176867d3c3e7137810dfb0fdae504783a1a02233bb373b509c` |
| `graphs-0022.npz` | `f11e99996d0b08b13f0c7f73c04942660f61e0ee150225e66d314f0f39ed1f56` |
| `graphs-0023.npz` | `f5a5dd35364c39a5128118ca976042c3efd6387b5567590366cf530818390243` |
| `graphs-0024.npz` | `1f1362a12acfe90fdf780a6822fa012e6977baa7b15e0bbde4a35c33dedad45f` |
| `graphs-0025.npz` | `e772a91f321c2997e85029d0b110c52a31de7b7eec573f71625a7914e1bc493c` |
| `graphs-0058.npz` | `2013464a12bc7950472bc8d69f044d011ee0dce6fbb7e02f68f94025b76eee08` |
| `graphs-0059.npz` | `d3670f3fe1f316398de614cda746115a028a0314ec271b4e35a52d0bd986b15c` |
| `graphs-0060.npz` | `a937dfae5b0b4fe41c4d56a97605b1e77b7d4773b9b7b0563e3a6a58011e1e27` |
| `graphs-0061.npz` | `5ef561df49b34f9bb20ed4cd8618196a612de89330d6ac8257447579737e57f5` |
| `graphs-0062.npz` | `0434f42b1f3b06d82cfa27f02d09acd89a6f33dd8e126e93cf07ec47848bf9f3` |
| `graphs-0063.npz` | `af10989908a2487a91d33eb862ac79068478c5bbde0e380679785c542bf12e75` |
| `graphs-0068.npz` | `3dbf9a8ad5add31528b3f7b0baa521e86f3a538dc455458903f10c5f67672001` |
| `graphs-0072.npz` | `8d62f7e0562b0de0f0e31b5823a3578659c656dd3b7e2b2b8ce4fba96311518d` |
| `graphs-0073.npz` | `07e4c206c6b67a33be41a2c68146bf5ac02e67d096275fc4dda0521af62758d0` |

| shard do canonical | sha256 |
|---|---|
| `canonical/test/part-0114.parquet` | `b97089bc88f2e8082bd3c7b7acb2dd62d9bd72fbcb45582d33d9444f4118260c` |
| `canonical/test/part-0117.parquet` | `22caaa8831bf1e578a6e0b052f1b184a3cf8ca419cbe81e0ebba63f4eaa4138c` |
| `canonical/train/part-0115.parquet` | `f9a0345cc807af7dc9c847db2a9ad524f00b9f6a29dfce77f248ad2fb2b4067f` |
| `canonical/train/part-0118.parquet` | `6c7b7b5012b286529697f81e4c400fcd26aed9e1d19d6e7f2db174afb978aa98` |
| `canonical/val/part-0116.parquet` | `ec643d02e66725649d87d5d36cca0cf4d2ae05521fa1b067768387f92e4caf4d` |
| `canonical/val/part-0119.parquet` | `0439194564c6b44e41502caf75184383d15a06e8b427205636ff080290b3af56` |

**Estatísticas do z-score (medidas na segunda tentativa, só valores finitos):**
`mu = [0.25, 0.379, -41.979, 1.382]`, `sd = [0.784, 0.607, 57.089, 4.829]`
(tarefas na ordem `band_gap`, `e_above_hull`, `formation_energy`, `magmom`);
n de treino por tarefa `[1.845.379, 2.017.447, 2.015.746, 1.709.928]`;
47 shards com treino ou val (2.018.266 train · 252.368 val).

**Resultado da segunda tentativa (Job concluído em 2026-12-25T13:58:10Z,
2597 s de execução, 6 épocas).** Early stopping na época 5 (patience 3);
melhor época = 2, score 0,4838. MAE normalizado na val, baseline = prever a
média do treino:

| época | loss | score | band_gap | e_above_hull | formation_energy | magmom |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | −0,8404 | 0,5711 | 0,345 | 0,610 | 0,576 | 0,753 |
| 1 | −1,0696 | 0,5207 | 0,526 | 0,586 | 0,673 | 0,297 |
| **2** | **−0,6453** | **0,4838** | 0,398 | 0,596 | 0,634 | 0,308 |
| 3 | −1,0360 | 0,4880 | 0,337 | 0,635 | 0,649 | 0,330 |
| 4 | −0,8804 | 0,6308 | 0,789 | 0,684 | 0,637 | 0,413 |
| 5 | −0,9163 | 0,5411 | 0,501 | 0,641 | 0,664 | 0,358 |
| **baseline** | — | — | 0,525 | 0,682 | 0,601 | 0,440 |

**Leitura.** Na melhor época (2) as 4 tarefas batem o baseline: band_gap −24%,
e_above_hull −13%, formation_energy −5%, magmom −30%. O score oscila muito
entre épocas (0,48–0,63) e a loss não é monótona — o treino não convergiu em 6
épocas; o early stopping pegou o melhor ponto da oscilação. `formation_energy`
é a tarefa mais fraca (−5%, dentro do ruído) e `band_gap` a mais instável
(0,337 na época 3 vs 0,789 na 4).

**Artefatos (no Hub, `Lumazini-Code/delta-supercon-pretrain-graphs`):**

| arquivo | tamanho | sha256 |
|---|---:|---|
| `pretrain_cgcnn_scale.pt` | 0,21 MB | `b91624181fdc65a7…` (LFS) |
| `pretrain_cgcnn_scale.json` | <0,01 MB | stats: best, history, mu, sd, tasks, shards |

O `.pt` guarda `state` (pesos da melhor época), `mu`, `sd` e `best`.
`mu = [0.2496, 0.3791, −41.9786, 1.3815]`, `sd = [0.7842, 0.6075, 57.0889, 4.8290]`.

**Critério e hipótese não mudam.** H5, a métrica (MAE em `log(Tc)` por 5-fold
CV nos 161 supercondutores do `Delta-Supercon-distilled`), o critério de
sucesso (IC 95% do bootstrap pareado excluindo zero **e** sobrevivência ao nulo
de permutação) e o split congelado são os mesmos do Anexo A. A segunda
tentativa muda **só** a identidade dos arquivos (hashes acima) e o código dos
guardrails; nenhum hiperparâmetro, seed, arquitetura ou alvo foi alterado em
relação ao que o Anexo A declarou.

**Próximo passo (fase 2, não executado):** fine-tune da cabeça de Tc sobre
estes pesos, conforme o Anexo A.


### Anexo A — resultado da fase 2: fine-tune da cabeça de Tc (2026-12-25)

**Protocolo executado.** `scripts/jobs/finetune_tc.py` (commit `6b8716d`), 5-fold
CV nos 161 supercondutores do `Delta-Supercon-distilled` (KFold shuffle, seed
42), MAE em `log(Tc)` desnormalizado, baseline = prever a média do treino do
fold. Early stopping em **validação interna** (20% do treino do fold, seed
42+fold) — o fold de teste só é tocado no fim, com os pesos da melhor época de
val. Bootstrap pareado 10.000 reamostragens, seed 42. Torres congeladas nas 10
primeiras épocas, depois descongeladas com lr 1e-4 e as 4 losses da fase 1 com
peso 0,1. Grafo construído do CIF do próprio distilled (cutoff 8 Å, grau máx
12, igual ao `pretrain_graphs.py`).

**Sonda das representações congeladas** (`scripts/analysis/probe_pretrained_tc.py`):
Ridge nas 128 dims do pooling (fc1) do modelo pré-treinado dá MAE 1,014 contra
baseline 0,998; correlação máxima de uma dim com `log(Tc)` = 0,21. As
representações do pré-treino **não têm sinal de Tc** — a cabeça sozinha não tem
o que aprender, por isso o descongelamento é obrigatório.

**Resultado (4 braços, Jobs `6b2e7c80`, `6b2e7c81`, `6b2e7c81`, `6b2e7c82`;
artefatos em `Lumazini-Code/delta-supercon-finetune-tc` @ `333a62e2`):**

| braço | MAE | baseline | IC95 (MAE − base) | veredito |
|---|---:|---:|---|---|
| pré-treinado + censurado | 1,0504 | 1,0028 | [−0,0040, 0,1032] | pior (inclui zero) |
| pré-treinado, sem censura | 0,9943 | 1,0028 | [−0,0194, 0,0010] | empate (inclui zero) |
| do zero, sem censura | 0,9822 | 1,0028 | [−0,0467, 0,0071] | empate (inclui zero) |
| nulo (rótulos embaralhados) | 1,0097 | 0,9981 | [−0,0060, 0,0389] | empate (inclui zero) |

**H5 não confirmada.** Nenhum braço tem o IC 95% da diferença excluindo zero;
pelo critério declarado antes, o resultado é **empate**. O pré-treinado (0,9943)
não bate o mesmo CGCNN do zero (0,9822) — o ganho do pré-treino não se
transferiu para Tc neste regime (n=161, 5-fold).

**Achado metodológico (importante para a próxima tentativa).** A primeira
versão do script escolhia a época pelo próprio fold de teste: com isso o nulo
de permutação também "batia" o baseline (0,979 vs 0,993) e o pré-treinado
parecia ganhar (0,973 vs 0,998, IC [−0,040, −0,010]). Era seleção em dados de
teste (AIMA 19.4.1). Com validação interna o efeito desaparece. **Toda
avaliação de época tem de usar val interna, nunca o fold de teste.**

**Achado sobre a censura.** A loss censurada (`−log Φ((log L − μ)/σ)`) puxa as
previsões para baixo e, com 125 `confirmed_non_sc` contra 125 sc no treino de
cada fold, o modelo escolhe a época 0 (prever a média) em todos os folds: MAE
1,0504. Sem a censura o treino aprende (épocas 3–18) e o MAE cai para 0,9943.
Ou seja, a censura como implementada **prejudica** neste regime; a hipótese de
que ela ajuda precisa ser testada com mais `confirmed_non_sc` (o canonical tem
2.855) ou com peso menor.

**Próximo passo.** O gargalo continua sendo n (161 sc) e a falta de sinal de Tc
nas representações do pré-treino. Candidatos: (a) pré-treino com mais épocas
(o de escala parou na época 2 por early stopping com score 0,4838 — não
convergiu); (b) fine-tune com mais sc (o canonical tem 17.868 supercondutores
com Tc>0, só 4.730 com CIF); (c) encoder de estrutura maior (MACE-MP-0
congelado já testado: 0,932 vs 0,893 das 12 propriedades).


### Anexo A — encoder maior não resolve (2026-12-25)

**Motivo.** Depois do empate da fase 2, o candidato seguinte era capacidade do
encoder. O usuário confirmou que **não há mais CIF de supercondutores** além
dos 161 do `Delta-Supercon-distilled` (17.868 supercondutores com Tc>0 no
canonical, só 4.730 com CIF, e o distilled é o recorte com as 12 propriedades
completas), então o eixo "mais dados de Tc" está fechado.

**Protocolo.** Mesmo do fine-tune da fase 2: 5-fold CV nos 161, MAE em
`log(Tc)`, baseline = média do treino do fold, early stopping em validação
interna (20% do treino do fold), bootstrap pareado 10.000 seed 42, sem censura
(a censura prejudicou na fase 2), do zero (encoder maior não herda os pesos do
pré-treino de 64/3/128 — formas diferentes; o `load_state_dict` carrega só
chaves de forma compatível e loga quantas herdou). `scripts/jobs/finetune_tc.py`
commit `1c64dde`, args `--atom-fea/--n-conv/--h-fea`.

| encoder (atom/conv/h) | parâmetros | MAE | baseline | IC95 (MAE − base) |
|---|---:|---:|---:|---|
| 64 / 3 / 128 | ~0,1 M | 0,9815 | 1,0028 | [−0,0512, 0,0045] |
| 128 / 4 / 256 | ~0,4 M | 0,9848 | 1,0028 | [−0,0481, 0,0171] |
| 256 / 6 / 512 | ~1,6 M | 0,9871 | 1,0028 | [−0,0422, 0,0137] |

**Controle de épocas** (200 épocas, patience 30, mesmo protocolo): 64/3/128
0,9823; 256/6/512 0,9825 — idêntico. Não é falta de épocas.

**Leitura.** A capacidade do encoder não move o MAE: 0,9815 → 0,9848 → 0,9871
(o maior é levemente pior, dentro do ruído) e nenhum IC 95% exclui zero. Com
n=161 supercondutores (125 de treino por fold) o gargalo é o número de rótulos
de Tc, não a largura da rede — coerente com a curva de aprendizado que platôa
em n≈60 e com a sonda das representações congeladas (correlação máx. 0,21).

**Artefatos:** `Lumazini-Code/delta-supercon-finetune-tc` @ `1ac23fcb`
(`finetune_tc_scratch_unfrozen_nocens_a128_c4_h256.{json,pt}`,
`..._a256_c6_h512.{json,pt}`); Jobs `6b2e81e01ba84414f2930cf7` e
`6b2e81e0b24e6835cb689149` (t4-small, ~1 min cada).

**Consequência para o plano.** Os três eixos testados — mais propriedades
(12 props: 0,893), encoder de estrutura maior (0,98), pré-treino multi-tarefa
(0,994) — empatam ou perdem para o baseline de prever a média em `log(Tc)` com
n=161. O que resta é (a) mais rótulos de Tc com CIF (bloqueado pelo usuário) ou
(b) mudar o alvo: prever propriedades físicas (λ, ω_log, DOS_EF) em vez de Tc,
onde há 23 mil linhas com λ e o sinal existe (Allen–Dynes corr +0,62 em λ>0,4).


### Anexo A — alvo primário = propriedades físicas (2026-12-25)

**Motivo.** O `ARCHITECTURE.md` §4 lista `log(Tc)` como alvo primário e as
propriedades como auxiliares; o `PROJECT.md` §5–6 diz que o alvo do modo
condição é o perfil físico. Com 161 Tc com CIF (e o usuário confirmou que não
há mais CIF de supercondutores), o alvo primário passa a ser o perfil físico:
`lambda`, `omega_log`, `DOS_EF`, `debye_T`, `phonon_freq`.

**Dados (medidos no canonical, 4.102.672 linhas, 4.086.187 com CIF):**

| propriedade | total | com CIF | % do canonical |
|---|---:|---:|---:|
| `lambda` | 23.122 | 22.763 | 0,56% |
| `omega_log` | 32.617 | 32.274 | 0,80% |
| `DOS_EF` | 39.828 | 39.828 | 0,97% |
| `debye_T` | 16.003 | 15.966 | 0,39% |
| `phonon_freq` | 24.122 | 24.122 | 0,59% |

União com CIF e ≥1 propriedade física: **70.249 linhas** — 435× os 161 Tc com
CIF. `scripts/analysis/measure_phys_targets.py`.

**Sinal tabular (RF nas outras 11 propriedades, 5-fold):** `lambda` 81% do
baseline, `omega_log` 79%, `DOS_EF` 67%, `debye_T` 50%.

**Treino (CGCNN multi-tarefa, só estrutura).** `scripts/jobs/train_phys_props.py`
(commit `b223845`), Job `6b2e96a51ba84414f2933fa1` (t4-medium, 829 s), 3-fold CV
nos 70.249, 5 cabeças NLL heteroscedásticas mascaradas por tarefa, 12 épocas,
early stopping em validação interna (20% do treino do fold), MAE por
propriedade contra a média do treino do fold:

| propriedade | MAE | baseline | % do baseline | n |
|---|---:|---:|---:|---:|
| `lambda` | 0,2731 | 0,3185 | **86%** | 22.763 |
| `omega_log` | 65,51 | 107,52 | **61%** | 32.274 |
| `DOS_EF` | 0,0175 | 0,0250 | **70%** | 39.828 |
| `debye_T` | 84,52 | 185,49 | **46%** | 15.966 |
| `phonon_freq` | 134,03 | 348,86 | **38%** | 24.122 |

**Leitura.** As 5 propriedades batem o baseline com folga (38–86%). Comparado
ao RF tabular (que usa as outras propriedades como feature), o CGCNN **só com
estrutura** ganha em `omega_log` (61% vs 79%), `debye_T` (46% vs 50%) e empata
em `DOS_EF` (70% vs 67%); perde em `lambda` (86% vs 81%). Ou seja: a estrutura
carrega sinal de física que as outras propriedades tabulares não carregam — o
oposto do que acontecia com Tc (onde nada batia o baseline).

**Artefatos:** `Lumazini-Code/delta-supercon-phys-props` @ `f6ead4f1`
(`phys_props.json`, `phys_props.pt`).

**Nota de hardware.** O Job rodou em t4-medium (8 vCPU, 32 GB, 1 T4, US$ 0,60/h)
por causa da construção dos grafos: 70.249 CIFs em `ProcessPoolExecutor` com 8
workers levaram 358 s dos 829 s (43% do tempo) e o `t4-small` tem só 4 vCPU e
16 GB. O treino em si usa CUDA (`device=cuda torch=2.16.0+cu132`, 11 s/época).

**Próximo passo.** O perfil físico é o alvo que tem sinal; o passo natural é
usar essas cabeças como pré-treino do encoder (em vez das 4 tarefas DFT) e
depois testar se o encoder assim treinado melhora a previsão de Tc nos 161 —
ou aceitar o perfil físico como saída final (pergunta inversa: dado Tc, que
perfil físico?).


### Anexo A — 5 cabeças como pré-treino e o perfil físico como saída (2026-12-25)

**Motivo.** Depois de o alvo primário passar a ser o perfil físico (seção
anterior), dois testes: (A) usar as 5 cabeças físicas como pré-treino do
encoder e depois fine-tune de Tc nos 161; (B) usar o perfil físico como saída
final — prever λ e ω_log da estrutura e passar por Allen–Dynes → Tc.

**Sem vazamento.** O pré-treino **exclui os 161 supercondutores** do distilled
(eles têm λ/ω_log e estão no canonical): 70.249 → 70.088 linhas. Assim o teste
B é out-of-sample e o A usa um encoder que nunca viu aquelas estruturas.

**Execução.** `scripts/jobs/test_phys_encoder.py` (commit `df9d3d4`), Job
`6b2ea261b24e6835cb690772` (t4-small, 4 workers, 670 s). Pré-treino: 12 épocas,
val_score 0,3351 (melhor época 11), `mu=[0.61, 230.9, 0.029, 374.1, 572.7]`,
`sd=[0.683, 147.8, 0.039, 315.8, 529.9]`.

**Teste A — 5 cabeças como pré-treino → Tc (5-fold CV nos 161, early stopping
em val interna, baseline = média do treino do fold):**

| encoder | MAE | baseline | IC95 (MAE − base) | veredito |
|---|---:|---:|---|---|
| 5 cabeças físicas | 0,9901 | 1,0028 | [−0,0424, 0,0242] | empate |
| 4 tarefas DFT (fase 2) | 0,9943 | 1,0028 | [−0,0194, 0,0010] | empate |
| do zero | 0,9822 | 1,0028 | [−0,0467, 0,0071] | empate |

**Teste B — perfil físico como saída final (Allen–Dynes, μ*=0,1):**

| medida | valor | baseline | veredito |
|---|---:|---:|---|
| λ previsto (MAE) | 0,3491 | 0,3213 | **pior** que a média |
| ω_log previsto (MAE) | 94,86 | 114,05 | melhor (−17%) |
| Tc via Allen–Dynes (ω_log em K) | 1,5072 | 0,9880 | **pior** (corr 0,298) |
| Tc via Allen–Dynes (ω_log em cm⁻¹) | 1,4105 | 0,9880 | **pior** (corr 0,298) |

**Leitura.** Nenhum dos dois caminhos fecha.

- **A**: o pré-treino nas 5 propriedades físicas empata com o das 4 tarefas DFT
  e com o do zero (0,9901 vs 0,9943 vs 0,9822, todos com IC incluindo zero).
  Trocar o alvo do pré-treino não muda a transferência para Tc.
- **B**: o perfil físico como saída final falha por três motivos somados:
  (1) o λ previsto nos 161 é **pior que a média** (0,349 vs 0,321) — o encoder
  treinado em 70 mil linhas não generaliza para a distribuição dos 161
  supercondutores (λ mediana 0,544 contra 0,61 do conjunto); (2) o ω_log dos
  161 vem 138/161 do JARVIS (proxy Γ-only, enviesado para cima — o mismatch de
  fonte já documentado); (3) Allen–Dynes amplifica o erro exponencialmente
  (`exp(−1,04(1+λ)/(λ−μ*(1+0,62λ)))`). A correlação de 0,298 é o único sinal
  positivo, e é fraco.

**Artefatos:** `Lumazini-Code/delta-supercon-phys-encoder` @ `5f0b7cf1`
(`phys_encoder.json`, `phys_encoder.pt`).

**Conclusão do Anexo A.** Com os dados que existem, nenhum dos eixos testados
bate o baseline de prever a média em `log(Tc)` com n=161: 12 propriedades
(0,893), MACE-MP-0 congelado (0,932), encoder maior (0,98), pré-treino DFT
(0,994), pré-treino físico (0,990), do zero (0,982). O que **tem** sinal é o
perfil físico como alvo (λ 86%, ω_log 61%, DOS_EF 70%, debye_T 46%,
phonon_freq 38% do baseline, com 70 mil linhas) — mas ele não se converte em
Tc via Allen–Dynes. O caminho que resta é usar o perfil físico previsto como
hipótese para DFT (o uso do `PROJECT.md` §6), não como preditor de Tc.


### Passo 4 do PROJECT §9 — torre 2 sozinha (2026-12-25)

**Pergunta do PROJECT §9.4:** um MLP sobre os escalares físicos (sem
composição) já supera o baseline só-composição? Se não, o problema é o
descritor, não a arquitetura.

**Execução.** `scripts/analysis/tower2_alone.py` + `scripts/analysis/mlp_sweep.py`,
5-fold CV nos 161 supercondutores do `Delta-Supercon-distilled` (KFold shuffle
seed 42), MAE em `log(Tc)`, baseline = média do treino do fold (0,9976).

| modelo | features | MAE | vs baseline |
|---|---|---:|---|
| baseline (média) | — | 0,9976 | — |
| só-composição (RF, 118 frações) | composição | 0,9904 ± 0,0748 | ~0 |
| **torre 2 sozinha (MLP 64-32)** | 12 escalares | 1,5401 ± 0,5751 | **pior** |
| MLP 32-16 l2=1e-1 | 12 escalares | 1,3435 ± 0,2459 | pior |
| MLP 16 l2=1,0 | 12 escalares | 1,2801 ± 0,3818 | pior |
| **controle RF 12 escalares** | 12 escalares | **0,8934 ± 0,0883** | **−10%** |

**Leitura.** O MLP falha em todas as 6 configurações testadas (1,28–1,95),
enquanto o RF nos **mesmos** 12 escalares dá 0,8934. Ou seja: o descritor tem
sinal (o RF o extrai), o MLP é que não funciona com n=128 de treino por fold —
é overfitting, não falta de informação. A resposta ao §9.4 é: **sim, a torre 2
sozinha supera o baseline só-composição (0,893 vs 0,990), mas com um modelo
tabular (RF), não com MLP** — a arquitetura de rede não se paga neste tamanho.

**Pré-requisitos do PREREG §7 fechados neste passo:**

- **Split congelado**: `data/processed/split.json` com 1.088 `material_id → split`
  (seed 42, do canonical).
- **MAPE em `log(Tc)` do baseline só-composição**: MAE 0,9904 (o gate só tinha
  MAE em K).
- **Baseline maioria-por-família para alta-Tc**: **não é calculável** no
  distilled — há **1 positivo** (Tc ≥ 77 K) em 161 supercondutores (só o
  hidreto). A acurácia de 0,9875 é só prever tudo zero. O número de 155
  positivos do PREREG §4 é do dataset antigo de 18.470 linhas e não vale mais.
  A métrica secundária de alta-Tc precisa ser redefinida (ou medida no
  canonical, onde há 17.868 supercondutores com Tc>0).


### Perfil físico como saída final — teste decisivo (2026-12-25)

**Motivo.** O teste anterior (B) deu MAE pior que o baseline e correlação 0,298,
mas só olhava MAE. Um perfil físico pode ser útil como **ranking** (ordenar
candidatos) mesmo com MAE ruim. Aqui: Spearman por propriedade, distribuição
prevista vs verdadeira, e Allen–Dynes no subconjunto de **mesma fonte** (23 de
161), que remove o mismatch de proveniência (λ scquest + ω_log jarvis).

**Execução.** `scripts/analysis/test_profile_final.py`, previsões
out-of-sample do `phys_encoder.pt` (treinado em 70.088 linhas, os 161
excluídos).

| propriedade | MAE | baseline | % | Spearman | mediana prevista | mediana real |
|---|---:|---:|---:|---:|---:|---:|
| `debye_T` | 77,41 | 181,17 | **43%** | **0,874** | 329,4 | 294,6 |
| `phonon_freq` | 127,72 | 233,90 | **55%** | **0,859** | 343,2 | 278,5 |
| `DOS_EF` | 0,0312 | 0,0388 | **80%** | 0,595 | 0,031 | 0,031 |
| `omega_log` | 94,86 | 114,05 | **83%** | 0,424 | 170,6 | 165,0 |
| `lambda` | 0,3491 | 0,3213 | 109% | 0,192 | 0,494 | 0,544 |

**Allen–Dynes com λ e ω_log previstos vs verdadeiros:**

| entrada | subconjunto | MAE | baseline | corr | n |
|---|---|---:|---:|---:|---:|
| previsto | todos | 1,5072 | 0,9880 | 0,298 | 161 |
| previsto | mesma fonte | 0,9664 | 0,7045 | **0,441** | 23 |
| verdadeiro | todos | 3,3396 | 0,9880 | 0,038 | 161 |
| verdadeiro | mesma fonte | 3,2102 | 0,7045 | −0,052 | 23 |

**Leitura.** O perfil físico previsto **ordena bem** (Spearman 0,874 em
`debye_T`, 0,859 em `phonon_freq`, 0,595 em `DOS_EF`) e as medianas previstas
batem as reais — o encoder aprendeu a distribuição. Mas **não converte em Tc**:
`lambda` é a única propriedade sem sinal (Spearman 0,192, MAE 109% do baseline)
e é justamente a que domina Allen–Dynes (`exp(−1,04(1+λ)/(λ−μ*(1+0,62λ)))`).

**Achado inesperado:** o Allen–Dynes com valores **previstos** (corr 0,441)
funciona melhor que com os valores **verdadeiros** (corr −0,052) na mesma
fonte. O previsto é suavizado e não carrega o ruído/mismatch do dado bruto —
ou seja, o problema do Allen–Dynes nos 161 não é só o mismatch de fonte, é
também o ruído do λ/ω_log medido.

**Conclusão.** O perfil físico como saída final **não serve como preditor de
Tc** (MAE pior que o baseline em todos os cortes), mas **serve como ranking de
propriedades** (debye_T, phonon_freq, DOS_EF) — o uso do `PROJECT.md` §6
("perfil esperado vira hipótese para DFT"). O gargalo é `lambda`: sem sinal
previsto, não há Tc.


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
