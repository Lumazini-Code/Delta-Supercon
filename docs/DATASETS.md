# Delta-SuperCon — levantamento de datasets

Levantamento feito em 2026-12-21. Números conferidos nas fontes citadas; onde a
fonte não fecha o número, está marcado como "não confirmado".

## 0. Estado de ingestão (2026-12-24)

Três estados possíveis por fonte, e a diferença importa:

- **canonical** — as linhas estão em `canonical/{train,val,test}/*.parquet`,
  contadas no `audit.json` do repo `Lumazini-Code/delta-supercon`. É o que o
  treino vê.
- **digest** — as partes Parquet existem em `parts/<fonte>/` no Hub, mas a
  consolidação ainda não rodou (ou rodou antes de a fonte entrar). Não está no
  canonical.
- **não processado** — nada foi baixado nem convertido.

O `audit.json` é a fonte autoritativa do primeiro estado; a listagem de
`parts/*/*.parquet` é a do segundo.

### 0.1 No canonical (24 fontes, 4.102.672 linhas)

Do `audit.json` gerado em 2026-12-24T22:15:06Z (merge `6b2d8feb`, 2414 s em
cpu-upgrade, `--full`). Gate 4/4. 120 shards em `canonical/{train,val,test}/`.
Este merge inclui `scdb`, `htsc2025` e `cerqueira_hydride` e anula `Tc_K = 0`
(ver §0.3).

| Fonte | Linhas no canonical | Partes no Hub | Cobertura |
|---|---:|---:|---|
| Alexandria | 2.605.570 | 270 (1.114,6 MB) | parcial — o levantamento fala em 5,8 M estruturas |
| GNoME | 494.136 | 28 (219,8 MB) | ~381 mil estáveis + o resto do summary |
| OQMD (toolkit) | 452.798 | 52 (149,2 MB) | parcial — o dump completo tem 1,3 M+ |
| COD | 372.440 | 81 (28.649 MB) | **completo** — 528.022 ids, 81 partes |
| MP dump | 108.107 | 147 (496,5 MB) | parcial — 154.719 na v2022.10.28 |
| MP train | 47.097 | 7 (98,4 MB) | MP v2022.10.28, cobertura maior que o mp_dump |
| Foundry/Stanev | 6.184 | 2 (0,8 MB) | ok |
| 3DSC_ICSD | 3.725 | 5 (0,3 MB) | ok |
| 3DSC_MP | 3.496 | 2 (1,3 MB) | ok |
| UCI (Hamidieh) | 3.070 | 2 (0,4 MB) | ok — só composição, `has_cif=False` |
| JARVIS-DFT | 2.343 | 5 (24,0 MB) | **93.902 linhas ingeridas**; 2.343 é o que "ganha" no coalesce |
| SuperCon MDR | 2.152 | 2 (0,5 MB) | ok |
| SCQuest | 1.483 | 3 (1,3 MB) | 42.337 fórmulas ingeridas; 1.483 é o que ganha no coalesce |
| AFLOW | 29 | 22 (7,2 MB) | **bloqueio por IP** — ver §3.8.1 |
| AFLOW Debye | 18 | (idem) | **na prática vazio** |
| phonondb | 2 | 1 (0,5 MB) | 4.000 linhas ingeridas; 2 é o que ganha no coalesce |
| HTSC-2025 | 17 | 1 (39 KB) | 140 estruturas (CIF + spacegroup), `Tc_K` vazio — tc previsto por DFT |
| SCDB | 5 | 1 (41 KB) | 842 fórmulas experimentais ingeridas; 5 é o que ganha no coalesce |

**Fontes ingeridas que não aparecem em `source`**: `jarvis_edos` (55.659
linhas), `mp_phonon` (26.413), `phonondb` (4.000), `scquest` (42.337),
`mp_train` (210.579), `cerqueira_hydride` (59 hidretos com `lambda`,
`omega_log` e `e_above_hull` — todas as fórmulas já existiam). O campo
`source` é a fonte de **menor prioridade numérica** que contribuiu qualquer
coisa — se a fórmula já existe em `mp_dump`/`mp_train`, o crédito vai para
ela. As propriedades entram pelo coalesce (é o que se vê no salto de
`debye_T` e `phonon_freq`).

Total de partes no Hub: **704 arquivos, 24 fontes**.

### 0.2 Digest feito, fora do canonical

| Fonte | Partes no Hub | Situação |
|---|---:|---|
| **OMat24** | 59 (441,4 MB) | 1.171.316 linhas do split de 1M. **0 fórmulas novas** — todas já estão no canonical. |
| **Matbench phonons** | 1 (0,2 MB) | 1.080 fórmulas, **0 novas**. |

### 0.3 Preenchimento das propriedades (2026-12-24)

| propriedade | preenchida | % | antes (2026-12-22) |
|---|---:|---:|---:|
| `eps_static` | 44.309 | 1,08% | 1,19% |
| `DOS_EF` | 39.796 | 0,97% | **0%** |
| `omega_log` | 32.821 | 0,80% | **0%** |
| `bulk_modulus`, `shear_modulus` | 24.616 | 0,60% | 0,66% |
| `phonon_freq` | 24.206 | 0,59% | 0,03% |
| `lambda` | 22.975 | 0,56% | **0%** |
| `debye_T` | 16.000 | 0,39% | 0,12% |
| `magmom` | 3.008.489 | 73,3% | 79,9% |
| `band_gap` | 3.364.601 | 82,0% | 90,1% |
| `formation_energy` | 3.710.046 | 90,4% | 99,5% |
| `e_above_hull` | 3.712.098 | 90,5% | 99,4% |
| `spacegroup`, `structure_cif` | 4.102.672 | 100% | 100% |

`pressure_state`: measured 851 · ambient 17.667 · absent 4.084.154.

**Rótulos**: superconductor **17.868** · confirmed_non_sc 2.855 ·
unidentified 4.081.949. `tc_stats`: 17.868 com Tc (>0), média 32,8 K,
máx 298 K. **`Tc_K = 0` anulado em 2026-12-24** (eram 3.848 linhas com zero,
que inflavam a contagem para 21.716 e puxavam a média para 26,9 K); a censura
`Tc_censoring_L` ficou intacta em 3.445 linhas (mediana 1,5 K).

**Tc alta**: Tc>100 K = **692** · Tc>150 K = **32** · Tc>200 K = **20** ·
Tc>100 com CIF = **54**.

**Famílias**: other 2.018.426 · heavy_fermion 1.205.998 · organic 315.184 ·
oxide 293.897 · **hydride 169.823** (nova) · cuprate 50.555 · carbon 28.082 ·
ferrite 11.069 · chevrel 9.638. Hidretos: 171 com Tc, 169.244 com CIF, 560
com pressão medida.

**Splits**: train 2.317.338 · test 1.495.666 · val 289.668.
**Tier**: A 3.359.855 · B 726.332 · D 16.448 · C 37.

### 0.3.1 Delta-Supercon-distilled: o regime completo (2026-12-24)

Dataset separado `Lumazini-Code/Delta-Supercon-distilled` com as linhas do
canonical que têm **todas as 12 propriedades numéricas preenchidas**
(`lambda`, `omega_log`, `DOS_EF`, `debye_T`, `phonon_freq`,
`e_above_hull`, `band_gap`, `formation_energy`, `magmom`, `eps_static`,
`bulk_modulus`, `shear_modulus`), mais `structure_cif` e `spacegroup`
não vazios.

**1.088 linhas** (train 790 · val 101 · test 197), 1.088 fórmulas únicas,
1.088 com CIF, 35 colunas. Todas de `mp_dump`. Família: other 859 ·
heavy_fermion 104 · carbon 68 · hydride 34 · oxide 21 · organic 2.
`label_state`: unidentified 802 · superconductor 161 · confirmed_non_sc 125.
Tc mediana dos 161: 2,74 K.

**Por que destilar.** O `docs/PROJECT.md` §2.1 manda reportar a métrica em
**dois regimes** — o esparso (todos os dados) e o **completo** ("avaliar
também no subconjunto com **todas** as propriedades presentes") — porque o
padrão de ausência é MNAR e o token "ausente" pode virar atalho em vez de
física. Medido: `lambda` está presente em 8,9% dos `confirmed_non_sc` contra
0,55% dos `unidentified` (16×) e por família vai de 2,96% (hidreto) a 0,02%
(cuprato, orgânico). O regime completo é a única avaliação que não passa por
esse atalho. Com 0,56% de `lambda` no canonical, esse subconjunto tem 1.088
linhas — pequeno, mas é o que existe; e serve para dimensionar o corte caso o
dataset de treino real fique pequeno.

**Expandir para as faixas vizinhas?** Medido em 2026-12-24 (scripts
`scripts/analysis/profile_missing_groups.py`, `measure_power.py`,
`measure_shortcut.py`):

| n_props | linhas | supercondutores | sc no teste | `lambda` |
|---:|---:|---:|---:|---:|
| 12 (completo) | 1.088 | 161 | 18 | 1.088 |
| 11 | 3.381 | 164 | 21 | 583 |
| 10 | 3.170 | 127 | 14 | 789 |
| 9 | 7.822 | 122 | 35 | 2.047 |
| 8 | 6.214 | 116 | 20 | 802 |
| ≥9 (cumulativo) | 15.461 | 574 | 88 | 4.507 |

O que falta é quase sempre `lambda`: em n=11, 2.798 de 3.381 têm **só**
`lambda` faltando (82,8%); em n=10 as combinações são `lambda`+`debye_T`
(1.269) e `lambda`+`omega_log` (619); em n=9 é `lambda`+`debye_T`+
`phonon_freq` (4.929). Ou seja, expandir traz de volta a propriedade escassa.

**O atalho (o número que decide)**: regressão logística com **só os 12 bits de
ausência** prevendo `superconductor` dá AUC de teste **0,960** no dataset
inteiro, **0,707** em n_props ≥ 9, 0,716 em ≥ 8; só com `n_props` (um número)
0,874 no inteiro e 0,627 em ≥ 9. No regime completo a máscara é constante, então
o atalho não existe; expandir para ≥ 9 o reabre em 0,707 — **todo AUC de
classificação em ≥ 9 deve ser comparado com esse piso**.

**Poder estatístico**: log(Tc) do regime completo (n=161) tem média 0,914 e
sd 1,296; no teste (18 sc) sd 1,026. Meia-largura do IC 95% da média para
n = 18 / 40 / 60 / 100 / 161 / 300 / 600: ±0,58 / 0,39 / 0,32 / 0,25 / 0,19 /
0,14 / 0,11. Com 18 supercondutores no teste o critério do PREREG (IC 95% do
bootstrap pareado excluindo zero) não distingue encoder nenhum — a diferença
teria de ser maior que ~46% relativo.

**Decisão que decorre**: expandir só para **n ≥ 9** (3,6× mais sc, 4,1× mais
`lambda`, 15.461 linhas) e com loss mascarada — não para n=11 isolado. Antes,
a curva de aprendizado no regime completo (§0.3.2).

**Como foi feito** (`scripts/jobs/distill_complete.py`, Job
`6b2d9dc5b24e6835cb65b208`, 84 s). O canonical tem 25,9 GB de parquet (106 GB
de `structure_cif` descomprimido); varrer tudo para achar 1.088 linhas seria
caro. O filtro roda **row group a row group**: lê primeiro as colunas leves,
decide se há candidato, e só então lê o row group completo com o CIF (78% dos
bytes). Grava `data/{train,val,test}.parquet` com `row_group_size` limitado
por bytes de CIF (150 MB, o viewer do Hub recusa row group acima de 300 MB) e
card com `configs/data_files` + `dataset_info.features`.


### 0.3.2 Curva de aprendizado do regime completo (2026-12-24)

Medido em 2026-12-24 (`scripts/analysis/learning_curve.py` e
`learning_curve_cv.py`; Jobs `6b2da81cb24e6835cb65ddcb` e
`6b2da89eb368fc37d99a2b41`). Alvo `log(Tc)` dos supercondutores, features só
as 12 propriedades numéricas (**sem** a estrutura — é o modelo tabular, não o
CGCNN/MACE do PREREG). Métrica: MAE em `log(Tc)` (mesma unidade, sem dividir
por y).

**5-fold CV sobre os 161 supercondutores** (sd de `log(Tc)` = 1,292):

| n de treino por fold | RF MAE | baseline (média) |
|---:|---:|---:|
| 20 | 1,048 ± 0,057 | 1,013 |
| 40 | 0,927 ± 0,088 | 0,984 |
| 60 | 0,857 ± 0,107 | 0,983 |
| 80 | 0,950 ± 0,118 | 1,000 |
| 100 | 0,883 ± 0,078 | 0,992 |
| 120 | 0,909 ± 0,085 | 0,998 |

Ridge (linear, 12 features cruas) é **pior que o baseline** em todos os
tamanhos (1,757 → 1,094). O **nulo** (rótulos embaralhados, RF n=120) dá
**1,054 ± 0,022** — acima do baseline, então não há vazamento.

**Leitura**: o RF cai de 1,05 (n=20) para ~0,86–0,91 e **platôa a partir de
n≈60**, sempre ~10% abaixo do baseline e longe do erro de treino (~0,48). Ou
seja: dentro dos 161 supercondutores, mais linhas do mesmo tipo **não** ajudam
(a curva já achatou em n=60) — e o teto é baixo (~9% de ganho sobre prever a
média). Com a divisão train/val fixa do dataset (125 sc treino, 18 val) a
curva é ainda mais ruidosa: RF val = 0,960 / 0,992 / 0,908 (n=30/60/120)
contra baseline 0,956.

**Consequência**: (1) o regime completo não tem sinal suficiente sozinho; (2)
o platô em n≈60 diz que o gargalo não é quantidade de linhas, é o que o
modelo enxerga — a estrutura (CIF) e/ou as propriedades que faltam; (3) se
expandir, tem de ser com feature melhor (encoder de estrutura), não só mais
linhas — a expansão para n≥9 (§0.3.1) só vale junto com isso.

### 0.3.3 Quais features dão sinal (2026-12-24)

Mesmo 5-fold CV nos 161 supercondutores, RF 200 árvores, alvo `log(Tc)`, MAE
em log Tc; baseline de prever a média = 0,998 (`feature_sets_compare.py`, Job
`6b2dacc3b24e6835cb65f94d`):

| conjunto | dim | MAE | vs baseline |
|---|---:|---:|---|
| 12 propriedades | 12 | 0,893 ± 0,088 | −10% |
| composição (frações elementares) | 118 | 0,990 ± 0,075 | ~0 |
| estrutura (6 descritores do CIF) | 6 | 0,973 ± 0,054 | −2% |
| props + comp | 130 | 0,892 ± 0,087 | igual a props |
| props + struct | 18 | **0,862 ± 0,048** | −14% |
| props + comp + struct | 136 | 0,861 ± 0,049 | igual a props+struct |

**Composição não acrescenta nada** — sozinha empata com o baseline e somada às
propriedades não muda o MAE. Descritores simples de estrutura (nº de átomos,
volume/átomo, densidade, nº do grupo espacial, distância mínima e média ao
vizinho) dão +3% sobre as propriedades. O eixo ainda não testado é o encoder de
estrutura aprendido (CGCNN / MACE-MP-0; ARCHITECTURE.md §2) — com n=161 só o
congelado (C) é viável.

**Allen–Dynes agora é calculável e falha** (`allen_dynes_baseline.py`, Job
`6b2dad641ba84414f290959c`): McMillan μ*=0,1 nos 156 de 161 com os dois
valores → MAE em log Tc **4,203**, correlação com log Tc **−0,023**. Testar as
duas unidades de `omega_log` (K e cm⁻¹) dá o mesmo. A causa é a proveniência
(`check_lambda_wlog_sources.py`, Job `6b2dade1b24e6835cb65ff09`):
`lambda` vem 160/161 da prioridade 20 (scquest) e `omega_log` vem 138/161 da
prioridade 5 (jarvis_dft, o `modes` do JARVIS, Γ-only, proxy enviesado para
cima); **137 dos 161 têm par misto** (λ scquest + ω_log jarvis) e `omega_log`
do JARVIS chega a **0,1 K**. É o mismatch de fonte que o PROJECT.md §7 mandava
validar antes de concluir: o baseline Allen–Dynes é ruído, não sinal.

### 0.3.4 Allen–Dynes por mesma fonte: o sinal existe no domínio físico (2026-12-25)

Recorte por proveniência no canonical inteiro (não só os 1.088 destilados):
`prop_sources` guarda a prioridade da fonte por propriedade. Linhas com
`lambda` e `omega_log`: **23.096**; com Tc > 0 também: **432**.

| grupo (λsrc / ωlogsrc) | n | MAE log Tc | baseline | corr |
|---|---:|---:|---:|---:|
| **mesma fonte (scquest/scquest)** | 244 | 1,864 | 0,952 | **+0,144** |
| mista (scquest/jarvis_dft) | 184 | 3,563 | 1,065 | −0,007 |
| cerqueira/cerqueira | 1 | 0,081 | — | — |

O par misto tem correlação zero; o par de mesma fonte tem +0,144. Mas o MAE
ainda é pior que o baseline porque McMillan diverge fora do domínio: das 239
linhas, 45 têm λ < 0,25, onde λ − μ*(1+0,62λ) → 0 e exp(−92) dá pred ≈ 0
(erro de log até −91). A mediana do erro é 0,089 (sem viés).

**No domínio físico o Allen–Dynes funciona** (μ*=0,1):

| filtro | n | MAE | baseline | corr |
|---|---:|---:|---:|---:|
| λ > 0,2 | 235 | 1,264 | 0,943 | +0,406 |
| λ > 0,3 | 222 | 1,000 | 0,940 | +0,552 |
| λ > 0,4 | **188** | **0,880** | 0,949 | **+0,624** |
| λ > 0,5 | 148 | 0,902 | 1,004 | **+0,700** |

Correlação por componente com λ>0,3: log λ → log Tc **+0,481**; log ω_log →
log Tc **+0,386**; log(λ·ω_log) → log Tc **+0,664** — o produto (a combinação
que a física prevê) correlaciona mais que cada um sozinho.

**O que isso significa**:
1. O sinal de física **existe** em λ e ω_log; o que falhava era fonte mista e
   domínio, não a fórmula. O baseline Allen–Dynes (McMillan, μ*=0,1) só é
   honesto para λ > 0,4 — e aí bate o baseline (MAE 0,880 vs 0,949).
2. A **cobertura é mínima**: 244 linhas de fonte única em 4,1 M (todas
   scquest), e nenhum Tc vem da mesma fonte que λ (Tc é de 3dsc_mp 330,
   foundry 36, supercon_mdr 35, scdb 18). Não existe fonte com (λ, ω_log, Tc)
   juntos em escala.
3. Hidretos de mesma fonte (n=11): Allen–Dynes subestima — La(ScH12)2 Tc 298 →
   pred 190; LaH18 271 → 189; AcH18 206 → 153. LuH vinha com Tc 294 K do
   `supercon_mdr` (prioridade 12) e λ=0,53 · ω_log 250 do scquest: Allen–Dynes
   prevê 3,9 K e LuH não tem Tc 294 K na literatura. **Tc substituído por
   3,9 K** no merge (`Tc_OVERRIDE = {"LuH": 3.9}`, `tc_flags =
   tc_override_manual`) — commit `f7ff252`, merge `6b2dbca1`; conferido de volta
   do Hub (1 linha, Tc 3,9).
4. Para a torre de física: **usar só pares da mesma fonte** e Allen–Dynes só no
   domínio; fora dele o baseline de média é mais honesto.

### 0.3.5 Encoder de estrutura congelado (MACE-MP-0) no regime completo (2026-12-25)

`scripts/analysis/mace_encoder.py` (HF Job `6b2dbfa6b24e6835cb663818`, T4,
34 s). MACE-MP-0 `small` congelado, descritores invariantes com pooling por
média (256 dims), 5-fold CV nos 161 supercondutores do Delta-Supercon-distilled,
alvo `log(Tc)`, MAE em log Tc; baseline da média = 0,998.

| conjunto | dim | Ridge | RF |
|---|---:|---:|---:|
| descritores MACE | 256 | 1,078 ± 0,056 | 0,932 ± 0,082 |
| 12 propriedades | 12 | 1,058 ± 0,191 | **0,893 ± 0,088** |
| descritores + 12 props | 268 | 1,048 ± 0,072 | 0,907 ± 0,080 |

**Leitura**: os descritores do MACE carregam sinal (0,932, 6,6% melhor que o
baseline) mas não batem as 12 propriedades (0,893), e somados a elas o RF
piora ligeiramente (0,907). Com n=161 e descritores 256-dim sem ajuste, o
descritor aprendido não fecha a lacuna: o platô da curva (§0.3.2) não é
"falta de feature de estrutura", é o limite do rótulo (Tc ruidoso, fonte
mista, 161 pontos). Resultado salvo em `analysis/mace_encoder_result.json`
e `analysis/mace_desc.npy` no repo do dataset.

Nota de execução: o Kaggle bloqueou o DNS do kernel (`pip` não resolveu
pypi.org, mesmo com `enable_internet: true`); o trabalho foi feito em HF Job
com GPU T4 (`t4-small`, US$0,40/h). `mace-torch` + `torch>=2.16` quebra
(`torch.jit.script` foi removido) — fixado `torch==2.5.1`.

### 0.4 Não processados

**Estrutura + DFT (§1):**

- **ICSD** — ~300 mil estruturas, licença comercial (bloqueio legal, não técnico).
- **Matbench** — 12 das 13 tarefas (só `phonons` foi digerido).
- **Matbench Discovery / WBM** — 256.963 estruturas de teste. O sAlex entrou via
  `alexandria`, mas o WBM não.

**Fônons e torre 2 (§2):**

- **Phonix** — ~20 mil compostos, fônons anharmônicos (v2026.03.28.1).
- **SuperBand** — 2.474 supercondutores com estrutura de bandas (18 bandas ×
  grade 32³). Dados no scidb.cn. Pesado e de nicho.
- **Bases de triagem de hidretos** (computacionais): Jiang 29.754 estruturas,
  Cerqueira 150.000 compostos, Sanna 1M+ — se publicarem λ e ω_log, seriam o
  maior salto possível na torre 2. **Checado em 2026-12-24: só o Cerqueira
  publica dados** — e não o dataset de 150 mil, só as duas tabelas do LaTeX
  do arXiv (59 hidretos com Tc, ω_log, ω², λ e E_hull). Ingerido como
  `cerqueira_hydride`. Jiang está no SI do APS (403, sem link aberto); Sanna
  tem 4 compostos; Hutcheon tem 15 linhas de tabela.

**Rótulos e Tc (§3):**

- **SCDB** (isspfml.cn) — 3.239 materiais, 100% experimentais, 100% com DOI,
  **`tc_under_pressure` em 919 = 1.501 pontos (pressão, Tc), 0–500 GPa**.
  Overlap: 1.020 fórmulas, 1.015 já no canonical (5 novas). O valor é a
  pressão, não fórmula nova.
- **HTSC-2025** (github `xqh19970407/HTSC-2025`) — 140 materiais com CIF + tc.
  138 fórmulas, 121 no canonical, **17 novas** (hidretos ternários Ca3H8W,
  Sr3H8Ru, LiCa3H8 e B-C-N como Al(BN)5). Tc 0–160 K, média 27,3 — **previsto
  por DFT/BCS, não medido**: entra só a estrutura, `Tc_K` fica vazio.
- **AutoSuperCon** (arXiv 2611.15627) — 20.354 entradas / 6.793 supercondutores
  com **8 parâmetros experimentais** (Hc2, gap, densidade de superfluido),
  extraídos por LLM de 47 mil preprints, validados contra o NIMS SuperCon
  (R²=0,96). **Sem link público de dados** no HTML do paper.
- **Hutcheon et al.** — 222 hidretos de alta pressão (Tc computacional e
  experimental).
- **Zhang et al.** — 5.713 entradas SuperCon+ICSD. **Pular** — redundante com
  `3dsc_icsd` e herda a licença comercial do ICSD.
- **OSC-Superconductor** (FINAL-Bench) — 8,7K linhas, modelo de Hubbard
  efetivo, **sem Tc e sem CIF**. Licença CC-BY-NC-4.0. **Não serve** — outro
  problema físico (d-wave, bicamadas torcidas).
- **Extras do HF** — `shreyaspullehf/superconductor-3dsc` (redundante com
  3dsc_mp), `shreyaspullehf/superconductor-dataset` (texto, não material),
  `colabfit/*` (conversões de JARVIS/MP/OQMD, redundante).

### 0.5 O que fazer, em ordem

1. **SCDB** — pressão (1.501 pontos), barato: API aberta, 130 páginas, ~3 min.
2. **HTSC-2025** — 17 fórmulas novas, trivial (JSON + CIF no GitHub).
3. **Bases de hidretos** — checado: só o Cerqueira publica (59 hidretos, já
   ingeridos). Jiang precisa do SI do APS; Sanna e Hutcheon não têm base.
4. **AutoSuperCon** — pedir os dados aos autores (Hc2 e gap em escala).
5. **Completar o que está parcial e já tem pipeline**: OQMD (452 mil de 1,3 M),
   Alexandria (2,6 M de 5,8 M), MP dump (108 mil).
6. **AFLOW** — 29 linhas é ruído. Retomar só quando o bloqueio por IP expirar
   (§3.8.1); o caminho do `positions_fractional` já está validado.

## 1. Estrutura cristalina + propriedades DFT (grandes)

Estado: ✅ canonical · 🟡 digest (partes no Hub, fora do canonical) · ⬜ não processado.

| Dataset | Estado | Tamanho | Conteúdo | Acesso |
|---|---|---|---|---|
| **Materials Project (MP)** | ✅ canonical (108.107 + 47.097 mp_train) | 154.719 estruturas na v2022.10.28 (Matbench Discovery); >200 mil entradas hoje | estrutura relaxada, energia de formação, e_above_hull, band gap, DOS, elasticidade, magnetismo | API com chave; dump público no Figshare (14 GB, `all_mp_tasks`) |
| **OQMD** | ✅ canonical (452.798; parcial) | 1,3 milhão+ materiais (v1.7, maio/2025) | GGA-PBE consistente, formação, hull, estrutura | dump MySQL (~100 GB), oqmd.org/download |
| **AFLOW (AFLOWLIB)** | ✅ canonical (29; bloqueio por IP) | >3 milhões de compostos | estrutura, gap, Debye (modelo quase-harmônico), elasticidade | aflow.org, API REST |
| **Alexandria** | ✅ canonical (2.605.570; parcial) | 5,8 milhões de estruturas (expansão 2025; 175 mil no hull); sAlex25 com 14 M fora do equilíbrio (forças/tensões) | estrutura, energia, hull | alexandria.icams.rub.de; sAlex no Matbench Discovery |
| **JARVIS-DFT (NIST)** | ✅ canonical (2.343; 93.902 linhas ingeridas) | ~75–76 mil materiais | optb88vdw/TBmBJ, gap, fônons, dielétrico, 2D (JARVIS-2D) | jarvis.nist.gov, API |
| **OMat24 (Meta FAIR)** | 🟡 digest (59 partes; 0 fórmulas novas) | 110 M+ cálculos DFT (101 M de treino, ~3,2 M materiais distintos) | energia, forças, tensão — feito para MLIP | Hugging Face `facebook/OMAT24` (LMDB/ASE) |
| **GNoME (DeepMind)** | ✅ canonical (494.136) | 2,2 M estruturas (380 mil estáveis) | estrutura + energia | dump público (Figshare) |
| **COD** | ✅ canonical (372.440) | 535.110 estruturas experimentais | CIF experimental | crystallography.net |
| **ICSD** | ⬜ não processado (licença comercial) | ~300 mil estruturas experimentais (não confirmado) | CIF experimental | comercial (licença) |

## 2. Fônons e acoplamento elétron-fônon (torre 2)

Avaliação feita em 2026-12-24 (medições próprias; onde não confirmado, marcado).

| Fonte | Tamanho | O que dá | Veredito |
|---|---|---|---|
| **JARVIS-DFT `modes`** | 13.910 de 93.902 registros | frequências de fônon no Γ; ω_log calculável para **10.778 fórmulas** | ✅ ingerido — 13.836 ω_log |
| **JARVIS `edos_pdos`** | 48.469 materiais | DOS eletrônico (a coluna `DOS_EF`) | ✅ ingerido — 55.659 linhas, DOS_EF em 100% |
| **phonondb.org** (NSF, novo) | **4.000 materiais** | API JSON aberta: `debye_temperature`, `max_frequency`, `gruneisen`, `kappa_total`, `average_lifetime` | ✅ ingerido — debye_T e phonon_freq em 4.000/4.000 |
| **MP Phonon DB v1.1** | 26.413 compostos, 85 GB | fônons, DOS, propriedades térmicas | ✅ ingerido — 26.413 linhas, 87 tars em streaming |
| **Phonix** | ~20.000 compostos | fônons anharmônicos, 6.800 com condutividade térmica | nicho (hidretos de alta pressão); baixa prioridade |
| **λ e ω_log** | — | **SCQuest deu 23.119 λ e 32.615 ω_log** | ver §2.2 |

### 2.1 ω_log sai do JARVIS `modes` (medido 2026-12-24)

O `jdft_3d-9-24-2025.json` (93.902 registros, já em `data/raw/jarvis/`) traz a
coluna `modes` — as frequências de fônon no ponto Γ, em cm⁻¹ — para **13.910**
materiais. Calculando ω_log = exp(mean(ln ω)) sobre os modos positivos:

- **10.778 fórmulas** com ω_log; mediana 152,9 cm⁻¹ ≈ 220 K;
- 610 de 3.972 modos amostrados são negativos (instabilidade dinâmica) — o
  cálculo descarta esses modos, então a fórmula precisa de pelo menos um modo
  positivo;
- o mesmo arquivo tem `Tc_supercon` para 1.056 materiais;
- cruzando com os rótulos de Tc de todas as fontes (14.184 fórmulas):
  **381 fórmulas com ω_log + Tc**.

**Ressalva:** `modes` é Γ-only, então ω_log sai enviesado para cima (o ω_log
real é média sobre a zona de Brillouin). Serve como **proxy**, não como valor
DFPT — tem de ir marcado em `prop_sources` e não pode ser tratado como medida.

### 2.2 λ e ω_log: o buraco começou a fechar

**SCQuest** (MaterialsAtlas) — API pública aberta, 52.459 grupos, 58.357
resultados de Tc, pressão 0–600 GPa, Tc até 473 K. Campos do registro (medido
em 371 registros de 200 grupos): `Tc_K` 89%, `pressure_GPa` 89%,
**`lambda_value` 46,6%**, **`wlog_K` 44,7%**, `mu_star` 28%, `h_fraction`
54%, `spacegroup_number` 70%, `geometry_cif` 46%, `ref_dois` 96%. No
subconjunto Tc ≥ 150 (319 grupos, 574 registros): λ 46,7%, ω_log 45,5%,
pressão 90,9%.

É o único banco aberto encontrado com **λ e ω_log em escala**. Limites: o CIF
(`/scquest/cifs/<id>.cif`) e o `api/export.csv` exigem login (Bearer no
`localStorage`, chave `mtoolbox.authToken`); `Tc_kind` é `calc` em 73% dos
registros (só `exp` entra em `Tc_K`); `mechanism` é `unknown` em 547 de 550.

O que mais existe, medido:

- **`kunyuan/dfpt-lambda-benchmark`** (GitHub) — **276 casos, 123 materiais
  únicos**, com `lambda_ref` e `omega_log_K` (264 dos 276). É benchmark de
  agente, não dataset de treino; serve como **validação**.
- **JARVIS-SuperconDB** (figshare 21370572, 9,4 MB) — 165 materiais 2D com
  cálculo de acoplamento elétron-fônon (McMillan–Allen–Dynes).
- **Inversão de Allen–Dynes** — com Tc e ω_log, λ sai de
  `Tc = (ω_log/1.2)·exp(−1.04(1+λ)/(λ−μ*(1+0.62λ)))`. **Mas é circular**: λ
  derivado de Tc não pode entrar como feature de um modelo que prevê Tc
  (vazamento). Só serve como rótulo fraco da torre de física, marcado e fora do
  caminho de predição.
- **DFPT/EPW** — 10²–10⁵ core-hours por material (o próprio benchmark diz).
  Não escala; no máximo para algumas centenas escolhidas por valor de
  informação.

## 3. Supercondutividade (rótulos e Tc)

| Fonte | Medição (2026-12-24) | Veredito |
|---|---|---|
| ✅ **SuperCon (NIMS)** | 55.492 linhas em partes; 14.079 fórmulas com Tc | já no canonical |
| ✅ **3DSC (Sommer et al. 2023)** | 3DSC_MP 11.546 linhas; 3DSC_ICSD 86.490 | já no canonical |
| ✅ **UCI (Hamidieh 2018)** | 21.263 linhas, 15.542 materiais, 15.295 fórmulas reduzidas. Overlap com `supercon_mdr`: 12.186; **novas: 3.109** | ingerido — composição pura (sem CIF) → `has_cif=False` |
| ✅ **SCQuest** | 42.337 fórmulas ingeridas (537 com Tc experimental) | ingerido — λ, ω_log, pressão, Tc |
| ✅ **SCDB** (isspfml.cn) | 3.239 materiais (3.046 experimentais, 193 calculados), 100% DOI. `tc_under_pressure` 919 (1.501 pontos, 0–500 GPa), `synthesis_pressure` 609. Famílias novas: nickelate 136, ruthenate 32, layered dichalcogenide 156, bismuth chalcogenide 36. Overlap: 1.020 fórmulas, 1.015 no canonical, 5 novas | ingerido — 842 fórmulas experimentais (1 linha por fórmula, maior Tc), 283 com pressão; sem CIF |
| ✅ **HTSC-2025** | 140 materiais com CIF + tc; 138 fórmulas, 121 no canonical, **17 novas**; Tc 0–160 K, média 27,3 | ingerido — 140 estruturas (CIF + spacegroup), `Tc_K` vazio: o tc da fonte é previsto por DFT, não medido |
| ⬜ **AutoSuperCon** | 20.354 entradas / 6.793 supercondutores, 8 parâmetros experimentais (Hc2, gap, densidade de superfluido), R²=0,96 vs NIMS | **vale** — sem link público de dados |
| ⬜ **Hutcheon et al.** | 222 hidretos de alta pressão | vale — pequeno |
| ⬜ **Zhang et al. (5.713)** | SuperCon + ICSD | **pular** — redundante com `3dsc_icsd` e herda a licença comercial do ICSD |
| ⬜ **OSC-Superconductor** (FINAL-Bench) | 8,7K linhas (active 2,0K / candidates 4,8K / submissions 2,0K). Colunas `t_ev`, `U_ev`, `A_dwave`, `sc_relevance` — modelo de Hubbard efetivo, **sem Tc e sem CIF**. Licença CC-BY-NC-4.0 | **não serve** — outro problema físico (d-wave, bicamadas torcidas), sem rótulo de Tc. No máximo teste OOD. |
| ⬜ `shreyaspullehf/superconductor-3dsc` | 5.773 linhas = 3DSC_MP (4041/866/866) | **redundante** — já temos `3dsc_mp` |
| ⬜ `shreyaspullehf/superconductor-dataset` | 1.086 documentos + 12.795 pares de busca semântica | texto, não material. Fora do escopo. |
| ✅ `atom-int-team/materials-project` | já ingerido como `mp_train` (210.579 linhas, 7 partes) | era o bug do `source="?"` — corrigido em 2026-12-24 |
| ⬜ `colabfit/*` | conversões de JARVIS/MP/OQMD | redundante |

### 3.1 Ordem de execução (2026-12-24)

1. **SCDB** — pressão (1.501 pontos), barato.
2. **HTSC-2025** — 17 fórmulas novas, trivial.
3. **Bases de hidretos** — checado: só o Cerqueira publica (59 hidretos, já
   ingeridos). Jiang precisa do SI do APS; Sanna e Hutcheon não têm base.
4. **AutoSuperCon** — pedir os dados aos autores.
5. **UCI** — ✅ feito.
6. **λ** — os dois conjuntos pequenos (165 + 123) como validação; decidir se a
   inversão de Allen–Dynes entra como rótulo fraco marcado.

## 4. Leitura para o plano

1. **Estrutura e propriedades escalares (DOS, gap, hull, Debye, fônons) têm de
   sobra** — MP, OQMD, AFLOW, Alexandria, JARVIS, OMat24, GNoME.
2. **O gargalo era λ e ω_log** — o SCQuest deu 23.119 λ e 32.615 ω_log (0,56% e
   0,79% do canonical). Ainda é ralo, mas deixou de ser zero. O caminho agora é
   densificar: bases de hidretos (Jiang, Cerqueira, Sanna) e AutoSuperCon.
3. **Supercondutividade rotulada cresceu**: 17.826 supercondutores (eram
   14.183), 678 com Tc>100 K, 23 com Tc>150 K, 16 com Tc>200 K. A cobertura de
   DFT continua dominada por convencionais.
4. **Duplicatas e proveniência são reais**: MP, OQMD, AFLOW e Alexandria
   compartilham estruturas do ICSD e têm polimorfos; o 3DSC_ICSD tem 86 mil
   estruturas para 9 mil entradas (múltiplas temperaturas de cristal). Dedupe
   por id de material e split por família continuam obrigatórios.

## 4.1 Comparação com o que outras redes usam

Da revisão *Machine Learning for Superconductor Discovery* (ACS Omega 2026,
PMC13261481), a tabela de bases usadas nos treinos:

| base | tamanho | nós temos |
|---|---|---|
| SuperCon (Stanev) | 16.400 | ✅ 2.152 no canonical (55.492 linhas nas partes) |
| SuperCon (Hamidieh/UCI) | 21.263 | ✅ ingerido |
| SuperCon (Zhang) | 13.138 | ✅ via supercon_mdr |
| SuperCon (Dan) | 13.000 | ✅ via supercon_mdr |
| SuperCon (Pereti) | 16.395 | ✅ via supercon_mdr |
| 3DSC_MP / 3DSC_ICSD | 5.759 / 9.150 | ✅ |
| Zhang et al. (SuperCon+ICSD) | 5.713 | ❌ descartado (redundante com 3dsc_icsd) |
| Liu et al. | 2.500 | ❌ |
| JARVIS-DFT | 55.723 | ✅ 93.902 linhas |
| Hutcheon (hidretos) | 222 | ❌ — só 15 linhas de tabela no artigo; repo 503 |
| Jiang (hidretos) | 29.754 | ❌ — SI do APS é **paywall** (Subscription Required), não bloqueio de IP |
| Cerqueira (hidretos) | 150.000 | ⚠️ 59 ingeridos (`cerqueira_hydride`) — só as tabelas do arXiv |
| Sanna (hidretos) | 1M+ | ❌ — 4 compostos no artigo |
| Wines et al. | 1.079 | ❌ |

**Veredito: o banco está pronto para treinar.** Em volume rotulado somos
maiores que qualquer uma dessas redes — 17.826 supercondutores contra 16.400 do
SuperCon e 14.909 do 3DSC somado. O que ainda falta não é volume, é
**profundidade de propriedade**: pressão (0,02%), λ (0,56%) e ω_log (0,79%)
continuam ralos, e é isso que limita a torre 2.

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

## 7. NOMAD — avaliação de ingest (2026-12-25)

**Acesso.** API v1 em `https://nomad-lab.eu/prod/v1/api/v1`, autenticada por
Bearer token (PAT da conta). Endpoints úteis: `POST /entries/query` (busca,
agregações, `required`), `POST /apps/search-quantities` (lista as quantidades
indexadas), `GET /openapi.json` (schema).

**Tamanho.** **19.448.150 entradas**; 9.421.223 com estrutura
(`structures.structure_original.cell_volume > 0`); 14.121.675 com
`geometry_optimization`. Programas: VASP 14,77 M · Gaussian 2,21 M · FHI-aims
1,39 M · Quantum Espresso 134 k · Octopus 108 k · ORCA 99 k. XC dominante:
PBE (13,6 M).

### 7.1 Propriedades que o NOMAD tem e nós NÃO temos

| propriedade (NOMAD) | entradas | o que é |
|---|---:|---|
| `electronic.dos_electronic_new` | 6.011.754 | DOS eletrônico (versão nova) |
| `electronic.dos_electronic` | 4.331.310 | DOS eletrônico (versão antiga) |
| `electronic.band_gap.value` | 6.308.310 | gap de banda |
| `electronic.band_structure_electronic` | 461.783 | estrutura de bandas |
| `electronic.dos_electronic.energy_fermi` | 590.631 | energia de Fermi |
| `electronic.dos_electronic.band_gap.energy_highest_occupied` | 644.074 | VBM |
| `electronic.dos_electronic.band_gap.energy_lowest_unoccupied` | 651.129 | CBM |
| `geometry_optimization.final_energy_difference` | 1.309.389 | ΔE da otimização |
| `geometry_optimization.final_force_maximum` | 1.208.374 | força máx. final |
| `structures.structure_conventional.wyckoff_sets` | 1.605.672 | sítios de Wyckoff |
| `electronic.density_charge` | 10.832 | densidade de carga |
| `structural.radial_distribution_function` | 5.020 | RDF |
| `dynamical.mean_squared_displacement` | 3.044 | MSD (difusão) |
| `electronic.band_structure_electronic.energy_fermi` | 10.969 | E_F da banda |
| `electronic.greens_functions_electronic` | 127 | funções de Green |
| `optoelectronic.solar_cell.*` | 43.108 | célula solar (eficiência, Voc, FF) |
| `vibrational.dos_phonon` | 1.285 | DOS de fônons |
| `vibrational.band_structure_phonon` | 1.227 | banda de fônons |
| `vibrational.heat_capacity_constant_volume` | 1.274 | C_v |
| `vibrational.energy_free_helmholtz` | 1.274 | F de Helmholtz |
| `mechanical.bulk_modulus.value` | 120 | bulk modulus |
| `mechanical.shear_modulus.value` | 117 | shear modulus |
| `mechanical.energy_volume_curve` | 5 | curva E(V) |
| `catalytic.*` | 11–30 | catálise (taxa, área) |
| `spectroscopic.spectra` | 2.284 | espectros |

**O que NÃO existe no NOMAD:** nenhuma quantidade de supercondutividade —
`superconductivity`, `tc`, `critical_temperature` não são doc quantities
(`search-quantities` com `supercond`/`critical` devolve 0). Também não há
`debye_temperature`, `lambda` (acoplamento elétron-fônon) nem `omega_log`.

### 7.2 O que o NOMAD tem que nós já temos (para comparar volume)

| propriedade | NOMAD | nosso canonical |
|---|---:|---:|
| `band_gap` | 6.308.310 | 3.350.456 |
| `DOS_EF` (DOS no E_F) | 6.011.754 (DOS completo) | 39.828 |
| `bulk_modulus` | 120 | 24.677 |
| `shear_modulus` | 117 | 24.677 |
| `phonon_freq` | 1.285 (DOS) | 24.122 |
| `debye_T` | 0 | 16.003 |
| `lambda` | 0 | 23.122 |
| `omega_log` | 0 | 32.617 |
| `Tc_K` | 0 | 17.868 |

### 7.3 Sobreposição com o nosso canonical

- **161 de 161 supercondutores** do `Delta-Supercon-distilled` têm a fórmula
  presente no NOMAD (convenção alfabética: `BaO3Ti`, não `BaTiO3`).
- Amostra de 60 fórmulas do canonical: **19 (32%)** presentes.
- Ou seja: o NOMAD é majoritariamente **outro conjunto** (VASP/Gaussian de
  literatura), com sobreposição parcial.

### 7.4 Armadilhas da API (medidas)

- **Convenção de fórmula**: `chemical_formula_reduced` é alfabética
  (`BaO3Ti`, `ClNa`, `B2Mg`). Buscar `BaTiO3`/`NaCl`/`MgB2` devolve 0.
- **`nested` quebra o servidor**: qualquer query com `nested`/`prefix` dá
  `500 RecursionError` (bug do NOMAD).
- **AND entre seções aninhadas falha silenciosamente**:
  `band_gap.value:gt` + `structures.structure_original.cell_volume:gt` devolve
  **3** (deveria ser ~6 M). O mesmo com `dos_electronic_new` + `structure_original`
  = 0. A combinação confiável é via `available_properties` (lista de strings).
- **`available_properties` é a chave para contar**: `dos_electronic_new` +
  `geometry_optimization` = 3.790.445; `band_gap` + `geometry_optimization` =
  491.273; `band_gap` + `structure_original` = 643.826.
- **`required` não valida nomes** (aceita qualquer string); a validação está no
  `query` (422 "is not a doc quantity").
- **Operadores**: `:gt`, `:lt`, `:gte`, `:lte`, `:any`, `:all` funcionam como
  sufixo; `$exists`/`exists` não existem. `optimade_filter` funciona
  (`nelements >= 2` → 18,3 M).
- **Agregações** funcionam: `aggregations.terms.quantity` com `size`.
- **AND entre seções DIFERENTES falha em silêncio** (confirmado no teste de
  2026-12-25): `band_gap.value:gt` + `structures.structure_original.n_sites:gt`
  devolve **3** (deveria ser ~6 M). **AND dentro da MESMA seção funciona**
  (`band_gap` + `dos_electronic_new` = 5.964.524). O AND das 4 quantidades da
  seção `electronic` dá **0** (exige todas presentes) — usar **OR** dentro da
  seção: `{"or": [...]}` dá 6.725.460.
- **Quantidade inteira não aceita `gt` com float**: `n_sites: {"gt": -1e30}`
  dá 400; usar `{"gt": 0}`.
- **`energy_fermi` não é searchable** (0 resultados em `search-quantities`) —
  não dá para fazer passada por ele.
- **`/entries/query` só devolve o VALOR das quantidades que estão na query**:
  uma passada por seção traz só a seção consultada (a passada de `band_gap`
  traz `electronic` mas não `structures`). Por isso o ingest faz uma passada
  por seção e agrega por fórmula.
- **Posições atômicas e `lattice_vectors` não são searchable**: só o archive
  tem (`/entries/archive/query`, ~2 MB por entrada, **rate-limited a 1 conexão
  a cada 5 s**). A célula vem por `results.material.topology[0].cell`
  (a, b, c em m; ângulos em rad).
- **`/entries/export` está quebrado** (devolve 1 byte) e tem limite de 100k.
- **`required.include` não traz seções `repeats=True`** (`band_gap.value` é uma)
  — usar `required.exclude`, que corta o payload de 33,5 KB para 8,7 KB por
  entrada (o peso morto é `quantities` 15,6 KB + `files` 4,5 KB).
- **A fórmula do NOMAD é alfabética** (`BaIr2Tc`) e o canonical usa
  `reduced_formula` do pymatgen (`BaTcIr2`): sem converter, o merge não casa.
- **`/entries/query` aceita `page_size` até 10000** (testado).

### 7.5 Avaliação do ingest

**O que valeria a pena:**

1. **`band_gap` + `DOS` (6,3 M e 6,0 M)** — é o que temos em 3,35 M e 39,8 k.
   O DOS completo (não só o valor em E_F) é uma feature nova: daria a forma da
   curva, não um escalar.
2. **`energy_fermi` (590 k)** e **VBM/CBM (644 k/651 k)** — não temos.
3. **`band_structure_electronic` (461 k)** — estrutura de bandas, não temos.
4. **`wyckoff_sets` (1,6 M)** — sítios de Wyckoff, não temos.
5. **`final_energy_difference` / `final_force_maximum` (1,3 M/1,2 M)** —
   qualidade da otimização, não temos.
6. **`radial_distribution_function` (5 k)**, **`mean_squared_displacement`
   (3 k)**, **`density_charge` (10,8 k)** — features de estrutura.

**O que NÃO vale:**

- **Tc / supercondutividade**: não existe. O NOMAD não resolve o gargalo
  central (161 Tc com CIF).
- **λ, ω_log, debye_T**: não existem.
- **fônons/elásticos**: 1.285 e 120 entradas — menos que o nosso (24 k e 24 k).

**Custo/benefício.** O ganho real é em `band_gap`/DOS (volume 2× e DOS
completo) e em features de estrutura que não temos (Wyckoff, RDF, MSD, E_F,
VBM/CBM, estrutura de bandas). O ingest é viável: API paginada, agregações
para contagem, `required` para projetar colunas. O risco é o mesmo de sempre:
a convenção de fórmula e o AND quebrado exigem cuidado na query.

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
  2026-12-24T22:15:06Z, merge `6b2d8feb`) para o canonical; listagem de
  `parts/*/*.parquet` do mesmo repo para o estado de digest. Contagens de
  partes e bytes medidas em 2026-12-24 via
  `HfApi.dataset_info(files_metadata=True)`.
- SCQuest (MaterialsAtlas) — https://materialsatlas.org/scquest/ ; API
  `/scquest/api/structures` (lista e detalhe abertos; CIF e `export.csv`
  exigem Bearer do `localStorage`, chave `mtoolbox.authToken`). Medido em
  2026-12-24: 52.459 grupos, 58.357 resultados de Tc, pressão 0–600 GPa, Tc até
  473 K.
- SCDB (Superconductor Database) — http://isspfml.cn/ ; API
  `/api/v1/materials` (3.239 materiais, 100% experimentais, 100% com DOI,
  `tc_under_pressure` em 919 = 1.501 pontos, 0–500 GPa). Medido em 2026-12-24.
- HTSC-2025 — https://github.com/xqh19970407/HTSC-2025 ; arXiv 2506.03837
  (Han, Gao et al., 2026). 140 materiais com CIF + tc, Tc 0–160 K.
- AutoSuperCon — arXiv 2611.15627 (Manium, Geisler, Hirschfeld, Coldea, 2026).
  20.354 entradas / 6.793 supercondutores, 8 parâmetros experimentais, R²=0,96
  contra o NIMS SuperCon. Sem link público de dados no HTML do paper.
- SuperBand — https://github.com/ljcj007/SuperBand ; 2.474 supercondutores com
  estrutura de bandas (18 bandas × grade 32³), dados no scidb.cn.
- Revisão de ML para supercondutores — Zhang, Zhong et al., ACS Omega 11(22),
  31853–31876 (2026) — https://pmc.ncbi.nlm.nih.gov/articles/PMC13261481/ ;
  tabela de bases usadas nos treinos em §4.1.
- JARVIS `edos_pdos` — figshare 14745327 (55.659 registros, `edos_up` de 300
  pontos; grade `linspace(-5, 9.95, 300)`, E_F no índice 100, normalizado pelo
  NELECT).
- phonondb.org — https://phonondb.org/api/materials (4.000 materiais, 71.997
  escalares; a lista não traz escalares, vêm do detalhe).
- UCI Superconductivity (Hamidieh 2018) — https://doi.org/10.24432/C53P47
- OMat24: dados em https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/
  (não no Hub — o repo `facebook/OMAT24` só tem README e `references/`);
  split de 1M em `251210/omat24_1M_251210.tar.gz`, 2,27 GB, 1.009.850 linhas
  em 11 subdatasets, conforme o README do repo.
- SCDB (Superconductor Database) — http://isspfml.cn/ ; API
  `/api/v1/materials?page=N&per_page=100` (3.239 materiais, 3.046
  experimentais; `tc_under_pressure` em 919 = 1.501 pontos, 0–500 GPa; sem
  CIF). Job `6b2d64bf1ba84414f28f9ce1`.
- Cerqueira, Sanna, Marques — arXiv 2403.13496 (“Searching Materials Space
  for Hydride Superconductors at Ambient Pressure”), tabelas `tab:propa` e
  `tab:propb` do fonte LaTeX do arXiv (59 hidretos com Tc, ω_log, ω², λ e
  E_hull; o dataset de 150 mil compostos não é publicado). Job
  `6b2d7520b24e6835cb652c7f`.
- Jiang, Luo, Iitaka et al. — Phys. Rev. B 111, 054505 (2025); arXiv 2410.20114
  (29.754 estruturas ternárias; o Supplemental Material do APS é paywall e não
  é ingerível).
- Delta-Supercon (canonical) — https://huggingface.co/datasets/Lumazini-Code/delta-supercon
- Delta-Supercon-distilled (regime completo) — https://huggingface.co/datasets/Lumazini-Code/Delta-Supercon-distilled
  (Job `6b2d9dc5b24e6835cb65b208`, 1.088 linhas com as 12 propriedades
  numéricas preenchidas; gerado por `scripts/jobs/distill_complete.py`).
