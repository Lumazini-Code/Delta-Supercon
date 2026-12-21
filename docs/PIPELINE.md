# Montagem do dataset canônico — problemas e pendências

Registro do que apareceu ao escrever e rodar `scripts/build_dataset.py`, e dos
métodos discutidos no `DATASETS.md` / `PROJECT.md` que **ainda não** estão no
código. Serve para o próximo agente não redescobrir as armadilhas nem refazer a
discussão.

## 1. O que o script faz hoje

Pipeline em `scripts/build_dataset.py`, na ordem do `DATASETS.md` §5.5:

1. Ingestão com SHA-256 e versão por fonte (SuperCon MDR, 3DSC_MP + CIFs,
   Foundry/Stanev).
2. Normalização: fórmula reduzida (pymatgen), Tc em K, pressão em GPa.
3. Dedupe por `StructureMatcher` dentro de cada fórmula reduzida.
4. Merge entre fontes: uma linha por material, demais fontes em `also_in`.
5. Rótulo: regra de Stanev, censura `L`, `label_state`, `pressure_state`.
6. Família: `sc_class` do 3DSC quando existe, senão regra por composição.
7. Join de propriedades: AFLOW Debye, MP summary, Alexandria, JARVIS-DFT.
8. `quality_tier` A/B/C/D.
9. Splits estratificados por família, por material, com família holdout.
10. Gate do §5.6 e congelamento (Parquet + JSONL + CIFs + audit + card + amostra).

Saída em `data/processed/`. O dataset é ignorado pelo Git (grande e
reproduzível); versiona-se só `audit.json`, `README.md` (card) e
`sample.jsonl`.

## 2. Armadilhas encontradas (todas custaram uma execução)

### 2.1 SuperCon MDR

- **A segunda linha do TSV é uma linha de códigos**, não de dados
  (`num, refno, commt, name, element, ma1, ...`). Ler sem `skiprows=[1]`
  contamina todas as colunas numéricas com texto.
- **Tc tem erros de digitação na fonte.** Casos reais: `PbCO3.2PbO+Ag2O`
  com Tc = 323 K e `ErBa2Cu3O7` com Tc = 275 K. Nenhum dos dois é
  supercondutor nessa faixa. O script marca `tc_flags=tc_implausivel` e
  remove o rótulo quando Tc > 150 K sem H na fórmula e sem pressão medida
  (só hidretos e medidas sob pressão sustentam valores assim).
- **Unidade de Tc vem em coluna separada** (`unit of Tc`); o arquivo real tem
  `K` e `k` (e `mK` em outras versões). Converter antes de qualquer média.
- **Pressão quase não existe**: `maximum pressure applied` preenchido em ~2%
  da amostra. O SuperCon exclui hidretos de alta pressão — é um buraco
  silencioso, não um dado ausente ao acaso.

### 2.2 3DSC_MP

- **O caminho da coluna `cif` não existe no disco.** A coluna traz
  `data/final/MP/cifs/<arquivo>.cif` (caminho do repositório original), mas o
  tar extrai em `data/raw/3dsc/MP/MP/cifs/` — um nível `MP` a mais. Resolver
  por **basename** com `rglob` a partir de `data/raw/3dsc`; concatenar o
  caminho da coluna devolve 100% de CIF ausente e derruba `quality_tier`,
  `structure_cif` e o dedupe em cascata.
- O tar tem entradas `._*` (AppleDouble) que não são CIF: filtrar por
  `Path(name).name.startswith("._")`.
- `sc_class` tem valores compostos (`Heavy_fermionChevrel`,
  `OxideHeavy_fermion`) que precisam de mapa explícito, senão viram família
  própria com 4 linhas.

### 2.3 JARVIS-DFT

- **O JSON mistura número e string nos mesmos campos** (`"na"`, `"None"`).
  Sem `pd.to_numeric(errors="coerce")` por coluna, o `to_parquet` falha com
  `ArrowTypeError: Expected bytes, got a 'float' object`.
- **`Tc_supercon` é rótulo calculado, não experimental.** Não entra como
  rótulo do dataset; no máximo como feature/validação, e isso ainda está em
  aberto.
- `spg_number` é número e o `spacegroup` do 3DSC é texto (`PMMM`). Misturar
  os dois na mesma coluna quebra o Parquet
  (`Could not convert 'PMMM' with type str: tried to convert to double`).
  Normalizar a coluna para string antes de qualquer join.

### 2.4 pandas

- **Criar a coluna de destino antes do merge anula o `suffixes`.** Se
  `base` já tem `band_gap` e a fonte também, o pandas gera
  `band_gap__jarvis`; mas se a coluna destino foi criada como `NaN` antes,
  o `suffixes` não gera nada e o join preenche **0** valores sem erro
  nenhum. Sintoma: `join de propriedades source=jarvis filled=0` com 2.145
  fórmulas em comum. Correção: renomear as colunas da fonte para o nome
  canônico **antes** do merge.
- **`g.index.to_numpy()` é read-only**; `rng.shuffle` estoura
  `ValueError: array is read-only`. Usar `.copy()`.
- **Chave de `groupby` com duas colunas é tupla** e não é serializável em
  JSON (`TypeError: keys must be str, int, float, bool or None, not tuple`).
  Converter para `"familia|label"` antes de gravar o audit.
- `material_id` precisa existir **antes** do gate (o gate checa material em
  dois splits), não só na escrita.

### 2.5 Fórmula com placeholder de dopante

- **`X` é placeholder de dopante desconhecido, não elemento.**
  `X1Ba0.6Y0.4Cu1O1` é "um dopante X no sítio do Ba" — não identifica material.
  O pymatgen aceita `X` como elemento dummy e devolve a fórmula reduzida sem
  erro, então 146 linhas passaram pelo filtro e viraram chave de dedupe. A
  checagem de placeholder precisa ser `(?<![A-Za-z])[xX](?![a-z])` (o `X` vem
  seguido de dígito) **e** conferir `comp.elements` depois do parse.

### 2.6 Ordem e desenho

- **Split por linha é vazamento.** A primeira versão sorteava linhas; com
  1.044 linhas e 997 materiais o gate acusou 6 materiais em dois splits. O
  split tem de ser por material, e o merge entre fontes tem de vir **antes**
  dele.
- **Etapa longa sem heartbeat parece travamento.** O merge entre fontes levava
  133 s sem emitir nada. Toda etapa longa precisa de heartbeat periódico — é o
  sinal que distingue "trabalhando" de "deadlock".

### 2.7 Ferramentas

- `host_shell` corta em 15–25 s mesmo com `timeout_s` maior quando o comando
  fica em foreground. Para processo longo: `setsid nohup ... > log 2>&1 <
  /dev/null & disown` e depois consultar com `pgrep -f`.
- `pkill -f <padrão>` dentro de `bash -lc` mata o próprio shell (o padrão
  casa com a linha de comando do shell). Matar por PID.
- `pymatgen` não expõe `__version__`; checar versão por
  `importlib.metadata`.

### 2.8 API do Materials Project (levantamento anterior)

- Sem `_fields` a API devolve **só** `material_id`.
- Campo inexistente retorna 400 com `Unknown field(s): ...`.
- `has_props.phonon` é rejeitado
  (`Request contains query parameters which cannot be used`).
- `urllib` sem `User-Agent` recebe `HTTP Error 403`; `curl` funciona.
- Não existe endpoint de supercondutividade/Tc.

## 3. Métodos discutidos e ainda não escritos

Em ordem de impacto no plano do `PROJECT.md`.

### 3.1 Bloqueantes da torre de física

- **`lambda` e `omega_log` não existem em nenhuma fonte aberta em escala.**
  Hoje ficam 100% ausentes e o gate reporta isso. Caminhos possíveis: DFPT/EPW
  para um subconjunto (HPC, não Kaggle), ou benchmark pequeno
  (`kunyuan/dfpt-lambda-benchmark`, 21 materiais) só para validar proxy.
- **`DOS(E_F)` ausente.** O MP tem DOS por material, mas o dump completo não
  foi ingerido; o sample de 2.000 linhas não cobre as fórmulas do dataset.
- **Baseline Allen–Dynes não é calculável** sem λ e ω_log. O gate registra
  `"nao calculavel"` em vez de inventar um número.

### 3.2 Loss e rótulo

- **Loss censurada** para `confirmed_non_sc`:
  `−log Φ((log L − μ)/σ)`. A coluna `Tc_censoring_L` já existe; a loss não.
- **Peso por família** (inverso da frequência, com teto) e/ou downsample do
  majoritário na cabeça de classificação — e **recalibrar depois**, porque
  reweighting muda a calibração (reportar ECE/cobertura nas duas versões).
- **Peso 1/n_structures por material**, para os cupratos (mais estruturas por
  material) não ganharem peso só por terem mais linhas.
- **Métrica macro por família e por faixa de Tc** (< 10 K, 10–50 K, > 50 K).

### 3.3 Dedupe e proveniência

- **Dedupe entre fontes por estrutura, não por fórmula.** Hoje o
  `StructureMatcher` roda só dentro do grupo da mesma fórmula reduzida; o
  merge entre fontes é por fórmula. Polimorfos e estruturas compartilhadas do
  ICSD (MP/OQMD/AFLOW/Alexandria) ainda podem passar.
- **Escolha do representante por menor energia / mais próximo da temperatura
  do experimento.** Hoje fica a fonte mais completa.
- **`n_structures` real** vem do 3DSC_ICSD (86.490 estruturas para 9.150
  entradas, múltiplas temperaturas de cristal) — não ingerido.
- **`prop_sources` por propriedade** existe como coluna vazia; falta
  preencher qual fonte deu cada valor.
- **`also_in`** hoje só lista a fonte; falta o id de material na outra fonte.

### 3.4 Fontes ainda não ingeridas

- MP phonon DB (26.413 compostos, 85 GB, Zenodo) — fônons e DOS.
- OQMD `all.hdf5` (561 MB) — só o índice de 1,4 M linhas está baixado.
- Alexandria completo (30 parquets, ~5 M linhas) — só o shard0.
- JARVIS-2D e OSC (C2DB) — devem entrar em **tabela separada** com
  `source='osc_2d'`, não misturados no bulk.
- UCI/Hamidieh — só baseline de composição, nunca entrada da torre de física.
- 3DSC_ICSD (4 colunas, sem estrutura) — contagem/validação.
- Literatura de hidretos de alta pressão — o SuperCon não cobre.

### 3.5 Treino e publicação

- **Imputação só dentro do fold de treino** (ajustar o imputer no treino e
  aplicar em treino e teste).
- **Teste de ablação do missingness**: zerar/trocar o padrão de ausência e ver
  quanto o score muda; se muda muito, o atalho é o missingness (MNAR).
- **Avaliar nos dois regimes**: subconjunto com todas as propriedades
  presentes e o esparso.
- **Splits gerados uma vez e commitados.** Hoje são regerados a cada execução
  (seed fixa, mas não congelados em arquivo).
- **Publicação no Hugging Face** com dataset card, hash de cada fonte,
  contagens por família e taxa de ausência por propriedade.
- **`quality_tier` de DFT** (convergido / divergente / inconsistente entre
  fontes) — hoje o tier mede completude de propriedades, não qualidade de
  cálculo.

## 3.8 Paralelização: tentada e revertida (2026-12-21)

**Resultado: o parse do MP dump voltou a ser serial, em `cpu-basic`.**

A paralelização com `ProcessPoolExecutor` foi implementada, medida e
**revertida** para o MP dump. O motivo é a razão memória/ganho:

| versão | memória | tempo/shard (10 mil) | resultado |
|---|---|---|---|
| serial, cpu-upgrade | 3,3 GB | ~93 s | ok |
| paralela, cpu-upgrade | **15,7 GB e subindo** | — | **SIGKILL** |
| serial, cpu-basic | **1,4 GB** | 221 s | ok |

O `calcs_reversed` do MP carrega `ionic_steps` com forças e tensões por passo
iônico: um shard de 156 MB comprimido vira um dict de ~13 GB. Qualquer
paralelização que mantenha o shard descomprimido em memória (para fatiar) morre
por OOM, e o streaming com `ijson` resolve a memória mas re-descomprime a cada
coluna.

**Decisão:** para fontes com payload grande por registro (MP dump), usar
**serial + `cpu-basic`**. O `cpu-basic` custa US$ 0,01/h contra US$ 0,03/h do
`cpu-upgrade` e, como o parse é single-thread de qualquer forma, o throughput é
o mesmo — o custo cai 3×.

**Onde a paralelização continua valendo:** fontes com payload pequeno por
registro (Alexandria: `structure` JSON de ~1 KB), onde o shard inteiro cabe
folgado na memória. Ali o ganho medido foi 4,7×.

### Regras que continuam válidas

1. **Detectar a cota real do container, não `os.cpu_count()`.** Dentro do Job,
   `os.cpu_count()` devolve os cores do **host** (64), não a cota do flavor
   (8 no `cpu-upgrade`); dimensionar por ele cria 63 workers disputando 8 cores.
   Ler `/sys/fs/cgroup/cpu.max` (v2) ou `cpu.cfs_quota_us`/`cpu.cfs_period_us` (v1).
2. **Lote fixo, nunca adaptativo para cima.** O teto de lote existe para limitar
   a memória **total em voo** (`workers × batch_size`). Adaptar o lote ao
   tamanho do shard fazia o lote crescer até o shard inteiro e o Job morrer.
3. **Medir a memória antes de paralelizar.** `json.loads` de um shard de 16,6 MB
   comprimido deu 1,4 GB de RSS; extrapolado para 156 MB, ~13 GB. Se o dict
   descomprimido não cabe com folga, não paralelize — troque de flavor.
4. **`pool.shutdown(wait=True)` antes do `flush()`** do upload, para não
   derrubar worker no meio de um commit.

## 3.8.1 AFLOW: I/O bound, threads obrigatórias

O AFLOW é o caso oposto do MP dump: o payload por registro é minúsculo (CIF de
~1,1 KB) e o custo está na **rede**, não na memória. Medido com 600 entradas:

| workers | tempo/entrada | resultado |
|---|---|---|
| 1 | 0,459 s | ok |
| 4 | 0,115 s | ok |
| 8 | 0,147 s | ok |
| **16** | **0,032–0,061 s** | **ótimo** |
| 32 | 0,161 s | degrada |
| 64 | 0,232 s | degrada |

**16 threads é o teto.** Acima disso o servidor do AFLOW limita por IP e o
throughput cai — 32 e 64 são piores que 16. Não adianta subir `--workers`.

Threads bastam (não `ProcessPoolExecutor`): a espera é de rede e não há estado
compartilhado entre as requisições. O GIL não atrapalha porque o tempo é gasto
em `socket.recv`.

### Armadilhas da API AFLUX

1. **`$paging(0,1)` devolve tudo, mas estoura em nspecies(3).** A API responde
   HTTP 500 quando o resultado é grande demais. `nspecies(2)` devolve 351.136
   entradas de uma vez (122 MB); `nspecies(3)` falha em qualquer bloco acima de
   64. O script tenta o bloco único e cai para paginação de 64 em 64.
2. **`$paging(n)` com n>0 é índice de página (1-based), não offset.** Devolve
   sempre 64 entradas. Página além do fim vem **vazia**, não com erro — é assim
   que se detecta o fim.
3. **Rajadas devolvem `DB Fail!null` ou `Lux Fail`.** Precisa de backoff entre
   chamadas. O erro é transitório: a mesma consulta passa segundos depois.
4. **`Pearson_symbol_relax` derruba a consulta com HTTP 500** quando pedido
   junto com os demais campos. Fica de fora; `spacegroup_relax` já identifica a
   simetria.
5. **O nome do CIF varia por repositório.** `AFLOWDATA/LIB2_WEB/CZn/60` →
   `CZn.60.cif` (pai.nome); `AFLOWDATA/ICSD_WEB/BCT/Cs1In3_...` →
   `Cs1In3_....cif` (nome). Tentar os dois candidatos em ordem.

### Escala real (medida 2026-12-21)

| nspecies | entradas | como foi medido |
|---|---|---|
| 1 | 40.643 | bloco único |
| 2 | 351.136 | bloco único |
| 3 | ~2,6–3,2 M | paginação: página 40.000 cheia, 50.000 vazia |
| 4 | 8.185 | bloco único |

Total ~3 milhões de entradas. A 0,061 s/entrada com 16 threads são **~50–61 h**
de download de CIF — não cabe em um Job só (limite de 8 h). Por isso o script
tem `--shard i/n`: fatia as entradas por índice (`entries[i::n]`, não bloco
contíguo, para que cada shard pegue entradas espalhadas e não um repositório só) e
nomeia as partes com o shard, então rodar `--shard 0/8` até `7/8` cobre o
conjunto sem sobreposição. `--skip-existing` retoma um shard interrompido.

### Janelas e retomada (corrigido 2026-12-21)

**O upload precisa acontecer por janela, não no fim.** A versão anterior
acumulava partes no `BatchUploader` e só fazia commit ao chegar em 25 partes.
Como nspecies=1 gera apenas ~3 partes, o commit nunca acontecia durante a
execução: o job `aflow-ns12` baixou 23.000 de 40.643 CIFs em 12 min e, ao ser
cancelado, **não deixou nada no Hub**. Regra: cada janela de `--window`
(padrão 2.000 entradas) é convertida, gravada e commitada na hora
(`batch_size=1`), então uma interrupção custa no máximo uma janela.

**O nome da janela é determinístico** (`aflow-ns<N>-s<i>of<n>-w<NNNNN>.parquet`,
índice da janela, não contador global), o que torna `--skip-existing` uma
checagem de existência no Hub. Isso substitui o esquema antigo de `part-NNNN`,
que dependia de um contador que reiniciava a cada execução.

**`get_paths_info` devolve lista vazia quando o caminho não existe — não
levanta exceção.** A checagem antiga fazia `try: get_paths_info(...); return
True`, ou seja, respondia "existe" para qualquer caminho e a retomada pularia
tudo. A resposta correta é `bool(info)`.

**Watchdog no download de CIF.** O servidor do AFLOW pode parar de responder sem
fechar a conexão, e as threads ficam penduradas no socket: o processo parece
vivo e o log fica mudo. `build_rows` emite heartbeat a cada 120 s com
`parado=<s desde o último CIF>` e um ERROR se nenhum CIF completar em 600 s.
Se o heartbeat parar de aparecer, o download travou — é esse o sinal, não a
ausência de log.

**Throughput varia muito com o estado do servidor.** A mesma janela de 2.000
entradas levou 272 s na execução de retomada (0,136 s/entrada) contra 0,032–0,061
s/entrada na medição de referência — o servidor do AFLOW limita por IP e a taxa
cai quando há outra execução recente. Não é bug do script; o watchdog distingue
lentidão (heartbeat com `parado` baixo) de travamento (`parado` alto).

### Medição de referência (nspecies=4, Job real)

8.185 entradas, 16 threads, **321 s** (0,039 s/entrada), 1 parte de 4,35 MB,
1 commit. Qualidade: 100% de CIF, `band_gap`, `formation_energy` e `spacegroup`
preenchidos. Famílias: 5.044 óxidos, 1.905 other, 578 heavy_fermion, 542
cuprates, 64 ferrites, 52 Chevrel.

## 3.8.2 Método de paralelização (para fontes de payload pequeno)

O gargalo dos Jobs não é rede nem disco: é o parse por material
(`Structure.from_dict` + `to(fmt="cif")`, ~9 ms cada, Python puro, segura o
GIL). Medido no `mp-dump-resume` com `cpu-upgrade`: **CPU 12% de 8 vCPU**
(~1 core) e 3,3 GB de 32 GB. Ou seja, 7 cores parados.

**Regra adotada em todo script de ingestão:**

1. **Workers = vCPU - 1.** Um core fica para o processo pai, que faz o trabalho
   serial (download, `gzip.decompress`, `json.loads`, pandas, upload). Deixar
   a folga também evita thrashing quando o container reporta mais vCPU do que
   entrega de fato. `--workers N` permite fixar manualmente.
2. **Distribuição round-robin** (`items[i::workers]`), nunca blocos contíguos:
   os materiais não têm custo uniforme (nsites varia muito) e o round-robin
   equilibra melhor.
3. **Payload mínimo para o worker.** Não mandar o shard inteiro por pickle:
   no MP dump vai só a fatia do dict colunar; no Alexandria, listas de tuplas.
   Pickle de objeto grande custa mais que o parse.
4. **Descompressão e `json.loads` ficam no pai** — são C e rápidos; paralelizar
   só o que é Python puro.
5. **Fallback serial** quando o lote é pequeno (`n < workers * 50`): o custo de
   subir o pool não se paga.
6. **`pool.shutdown(wait=True)` antes do `flush()`** do upload, para não
   derrubar worker no meio de um commit.
7. **Enviar em lotes pequenos (`BATCH_KEYS = 2000`), nunca o shard inteiro por
   worker.** Fatiar o dict colunar em `workers` cópias faz cada processo receber
   uma cópia de `calcs_reversed` (o grosso do payload) e o Job morre por OOM: um
   shard do MP de 156 MB comprimido vira centenas de MB de dict, ×7 workers.
   Com lotes de 2.000 chaves o pico medido é 151 MB para 6.000 materiais.
8. **Detectar a cota real do container, não `os.cpu_count()`.** Dentro do Job,
   `os.cpu_count()` devolve os cores do **host** (64), não a cota do flavor
   (8 no `cpu-upgrade`); dimensionar por ele cria 63 workers disputando 8 cores
   e fica mais lento que serial. Ler `/sys/fs/cgroup/cpu.max` (v2) ou
   `cpu.cfs_quota_us`/`cpu.cfs_period_us` (v1).

**Medido localmente** (400 materiais sintéticos, 11 workers): MP dump 0,31 s →
0,06 s (**5,2×**), Alexandria 0,30 s → 0,05 s (**5,8×**), resultado idêntico ao
serial.

## 3.9 Execução em escala no Hugging Face (2026-12-21)

O dataset real não passa pela máquina local: cada fonte é ingerida por um
**HF Job** que baixa da origem, normaliza e escreve as partes no repo
`Lumazini-Code/delta-supercon` via API. A consolidação é outro Job.

- `scripts/job_ingest.py` — uma fonte por Job (`--source`), partes de 20 mil
  linhas em `parts/<fonte>/part-NNNN.parquet`.
- `scripts/job_consolidate.py` — lê as partes, deduplica por fórmula, resolve
  rótulo, gera splits e gate, publica `canonical.parquet` + `audit.json` +
  `sample.jsonl` + card.

**Armadilhas do HF Jobs** (todas custaram uma execução):

- `/data` é reservado para artefatos do Job; monte o volume em outro caminho.
- Volumes de dataset/model/space são **read-only**; a escrita no repo tem de ser
  por `upload_file` (o Job fala direto com o Hub).
- Upload de arquivo único grande (77 MB) **estagna sem erro**; fatiar em partes
  de 20 mil linhas resolve.
- `--verbose` tem de vir antes do subcomando no argparse.

**Resultado da execução** (9 fontes, 1.539.839 linhas brutas):

| fonte | linhas brutas | linhas após dedupe |
|---|---|---|
| oqmd_toolkit | 1.021.320 | 450.468 |
| jarvis_dft | 187.804 | 65.321 |
| mp_toolkit | 133.420 | 44.656 |
| 3dsc_icsd | 86.490 | 56 |
| supercon_mdr | 55.492 | 2.179 |
| foundry_superconductivity | 32.812 | 10.018 |
| 3dsc_mp | 11.546 | 3.541 |
| aflow_debye | 9.792 | 22 |
| matbench_phonons | 1.163 | — |

Total consolidado: **576.261 materiais únicos**, 18.077 com Tc (média 20,0 K,
máx 294 K), gate 4/4. Preenchimento: `e_above_hull` 97,6%,
`formation_energy` 97,3%, `structure_cif` 100%, `spacegroup` 100%,
`band_gap` 12,0%, `magmom` 11,2%, `bulk_modulus` 3,6%.
`lambda`, `omega_log`, `DOS_EF`, `phonon_freq`, `debye_T`: 100% ausentes.

## 4. Estado medido da última execução

```
18.470 materiais · 15.905 com Tc (média 22,6 K, máx 294 K)
família: other 7482 · cuprate 6744 · ferrite 1778 · heavy_fermion 1163
         oxide 729 · carbon 305 · chevrel 269
label_state: superconductor 14069 · unidentified 2906 · confirmed_non_sc 1495
split: train 13847 · test 2893 · val 1730
tier: A 1929 · B 3830 · C 299 · D 12412
gate: 4/4 passam · baseline só-composição MAE 17,3 K no teste
```

Preenchimento: `band_gap`/`e_above_hull` 32,5%, `spacegroup` 40,3%,
`formation_energy` 11,5%, `debye_T` 4,7%, `structure_cif` 30,9% (5.759
CIFs). `lambda`, `omega_log`, `DOS_EF`, `phonon_freq`: 100% ausentes.

Reproduzir:

```bash
uv run --with pandas --with pyarrow --with pymatgen python scripts/build_dataset.py
```

Log JSON Lines em `logs/build_dataset-<utc>.jsonl` (~150 s, 18 etapas com
início/fim e heartbeat).

## Fontes

- SuperCon (NIMS) — https://doi.org/10.48505/nims.3739
- 3DSC_MP — https://doi.org/10.6084/m9.figshare.c.6914407.v1
- JARVIS-DFT 3D — https://doi.org/10.6084/m9.figshare.6815699.v11
- Materials Project API — https://api.materialsproject.org
- AFLOW — https://aflow.org
- Alexandria — https://alexandria.icams.rub.de
- Foundry/Stanev SuperCon limpo — Stanev et al., npj Comput. Mater. 4, 29
  (2018) — https://doi.org/10.1038/s41524-018-0085-8
- Regra de Tc (média se σ < 5 K, senão exclui) — Stanev et al. (2018), acima
- Estrutura do pipeline e gate — `DATASETS.md` §5.5 e §5.6
- Armadilhas de API do MP — observadas em `scripts/fetch_mp.py` e
  `logs/fetch_mp-*.jsonl`
