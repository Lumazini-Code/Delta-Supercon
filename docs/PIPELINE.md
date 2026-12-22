# Montagem do dataset canônico — problemas e pendências

Registro do que apareceu ao escrever e rodar `scripts/data/build_dataset.py`, e dos
métodos discutidos no `docs/DATASETS.md` / `docs/PROJECT.md` que **ainda não** estão no
código. Serve para o próximo agente não redescobrir as armadilhas nem refazer a
discussão.

## 1. O que o script faz hoje

Pipeline em `scripts/data/build_dataset.py`, na ordem do `docs/DATASETS.md` §5.5:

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

Em ordem de impacto no plano do `docs/PROJECT.md`.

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

### O gargalo do AFLOW e a rede, nao a CPU (medido 2026-12-21)

Medi o mesmo benchmark (600 CIFs, `nspecies=4`) em dois flavors, com a cota
real do cgroup lida de `/sys/fs/cgroup/cpu.max`:

| flavor | cgroup | `os.cpu_count()` | workers | s/entrada |
|---|---|---|---|---|
| cpu-basic | **2 vCPU** | 16 | 8 | 0,0666 |
| cpu-basic | 2 vCPU | 16 | 16 | 0,1337 |
| cpu-upgrade | **8 vCPU** | 64 | 8 | 0,0640 |

**Quadruplicar a CPU nao muda nada**: 0,0666 contra 0,0640 s/entrada, 4% de
diferenca. O download do CIF e limitado pela rede e pelo servidor do AFLOW,
nao pelo processamento. `cpu-upgrade` custa 3x mais e entrega o mesmo.

**Mais threads que vCPU piora.** No `cpu-basic` (2 vCPU), 16 threads ficam 2x
mais lentas que 8: as threads competem pelo GIL e pelo escalonador sem ganhar
paralelismo de I/O. A regra e `workers ~= 4 x vCPUs`, nao um numero fixo.

**`os.cpu_count()` mente dentro do Job.** Devolve os cores do host (16 no
`cpu-basic`, 64 no `cpu-upgrade`), nao a cota do flavor. Dimensionar por ele
cria threads demais. Ler sempre `/sys/fs/cgroup/cpu.max`.

**O `cpu-upgrade` travou em `workers=8`** e ficou 5+ min sem log, enquanto o
`cpu-basic` completou os mesmos 8 workers em 39,9 s. Nao investiguei a causa
(pode ser o proprio servidor do AFLOW limitando por IP, ja que os dois Jobs
tinham IPs distintos: 54.197.154.154 e 3.221.102.88).

### Consequencia para o plano

O `nspecies=3` (~3 milhoes de entradas) a 0,064 s/entrada sao **~53 h** de
download, independente do flavor. Nao ha ganho em pagar `cpu-upgrade`.

O caminho para acelerar e **paralelizar entre Jobs**, nao dentro do Job: cada
Job tem IP de saida proprio (medido), entao o limite por IP do servidor do
AFLOW e por Job. Com 4 Jobs simultaneos em `cpu-basic`, o `nspecies=3` cai
para ~13 h ao custo de 4 x US$ 0,01/h.

Risco a medir antes de escalar: se o limite for por conta/repositorio e nao
por IP, os Jobs paralelos vao degradar juntos. O teste e rodar 2 Jobs com
`--shard 0/2` e `--shard 1/2` e comparar o s/entrada com o de um Job so.

### Correcao: o gargalo NAO e a rede — e o servidor do AFLOW saturado (2026-12-21)

A medicao anterior (0,064 s/entrada em ambos os flavors) comparou dois Jobs
rodando ao mesmo tempo, os dois batendo no mesmo servidor. O numero estava
contaminado pela contencao, nao medindo o limite de cada flavor.

Medicao limpa, com amostra virgem (sem cache de CDN) e um Job por vez:

| condicao | workers | s/entrada |
|---|---|---|
| amostra fria | 8 | **0,1864** |
| amostra quente (mesmas URLs) | 16 | 0,0102 |
| amostra quente (mesmas URLs) | 24 | 0,0069 |

**O CDN do aflowlib cacheia por URL.** Repetir a mesma amostra da 18x de
ganho aparente (0,1864 -> 0,0102). Qualquer benchmark que reuse URLs mede o
cache, nao o servidor. Sempre usar faixa virgem do conjunto.

**O servidor satura e nao recupera.** No Job de producao (`aflow-ns1-resume`),
o heartbeat mostra a taxa despencando e travando:

```
20:38  cif 702/2000 ok=528 pendentes=1298
20:40  cif 734/2000 ok=528 pendentes=1266   +32 em 120s
20:42  cif 766/2000 ok=528 pendentes=1234   +32 em 120s
20:44  cif 798/2000 ok=528 pendentes=1202   +32 em 120s
```

32 CIFs a cada 120 s = **3,75 s/entrada**, contra 0,1864 medido limpo. O `ok`
congelou em 528: os downloads passam a falhar e o `_fetch_cif` engole a excecao
devolvendo `""`. O Job continua vivo, logando heartbeat, sem avancar — foi
exatamente o "travou 20 min sem printar nada" observado.

**Nao ha download em massa.** `AFLOWDATA/LIB2_RAW.tar.gz` e
`LIB2_RAW.tar` respondem 200 mas com `Content-Type: text/html` e 98 KB: sao
paginas de listagem, nao arquivos. O CIF so existe por entrada.

### O que fazer

1. **Nao paralelizar entre Jobs.** Os Jobs tem IPs distintos (medido:
   54.197.154.154, 3.221.102.88, 54.175.197.129, 13.216.70.222), mas o limite
   e do servidor, nao do IP: mais Jobs saturam mais rapido.
2. **Backoff agressivo e falha visivel.** `_fetch_cif` deve contar falhas e
   abortar a janela quando a taxa cair abaixo de um piso, em vez de gravar
   linhas sem CIF silenciosamente.
3. **Aceitar o ritmo.** A ~0,19 s/entrada limpo, o `nspecies=3` (~3 milhoes)
   sao ~158 h. O gargalo e externo e nao ha flavor nem paralelismo que resolva.
4. **Reaproveitar o cache.** Como o CDN cacheia por URL, reprocessar uma faixa
   ja visitada e barato. Util para retomar janelas que falharam.

### Alternativa ao download de CIF: o AFLUX entrega as posicoes atomicas (2026-12-21)

O gargalo do AFLOW era baixar um CIF por entrada (1 requisicao por estrutura).
O AFLUX aceita campos que **nao estavam sendo pedidos** e que dispensam o CIF:

| campo | conteudo |
|---|---|
| `geometry` | a, b, c, alpha, beta, gamma (parametros de rede) |
| `species` | elementos unicos da celula |
| `positions_fractional` | lista de coordenadas fracionarias, uma por atomo |
| `positions_cartesian` | idem, em Angstrom |
| `natoms` | numero de atomos |

Com esses cinco campos da para reconstruir a estrutura inteira com pymatgen:

```python
lat = Lattice.from_parameters(*geometry)
st = Structure(lat, species_expandido_por_composicao, positions_fractional)
cif = st.to(fmt="cif")
```

Validado: `Al2Li2O12Si4` reconstruido como `LiAl(SiO3)2`, grupo espacial C2/c
(15), 20 atomos — identico ao CIF servido pelo aflowlib.

**Ganho medido**: uma requisicao traz **64 estruturas completas** (73 KB) em vez
de 1 CIF. Medido em 10 paginas do `nspecies=4`: 640 entradas em 37,4 s =
**0,0585 s/entrada**, contra 0,1864 s/entrada do CIF frio. Sao **3,2x** mais
rapido e 64x menos requisicoes — o que importa porque o limite do servidor e
por requisicao, nao por byte.

`coordinates` (sem sufixo) devolve `DB Fail!null`; os nomes validos sao
`positions_fractional` e `positions_cartesian`.

### Mirrors: nao existem

`aflowlib.duke.edu`, `aflowlib.org` e `aflow.org` resolvem todos para
**152.3.67.67** — mesmo servidor, mesmo limite. Servem o mesmo CIF e a mesma
API, entao trocar de hostname nao contorna a saturacao.

### O que continua sem alternativa

- **Sem bulk download.** `AFLOWDATA/LIB2_RAW.tar.gz` responde 200 mas e uma
  pagina HTML de 98 KB, nao um arquivo.
- **Sem filtro por elemento.** `element(Si)` devolve `DB Fail!null`; nao da
  para fatiar o `nspecies=3` em consultas menores.
- **`$paging(0,1)` estoura no `nspecies=3`** (HTTP 500); so a paginacao de 64
  funciona, o que faz do `positions_fractional` o unico caminho viavel: 3
  milhoes de entradas / 64 por pagina = ~47 mil requisicoes, contra 3 milhoes
  de CIFs.

### BLOQUEIO: o servidor do AFLOW recusa os IPs dos HF Jobs (2026-12-21)

Depois de varias rajadas, o servidor do AFLOW passou a **recusar conexoes dos
IPs da AWS** usados pelos HF Jobs. O sintoma e `Connection timed out` (Errno
110) em todas as tentativas, nao `DB Fail` nem HTTP 500.

Teste de dentro de um Job (`scripts/tests/net_test.py`):

```
aflow.org            ip=152.3.67.67   FALHOU 25.1s  <urlopen error timed out>
aflowlib.duke.edu    ip=152.3.67.67   FALHOU 25.0s  <urlopen error timed out>
aflowlib.org         ip=152.3.67.67   FALHOU 25.0s  <urlopen error timed out>
huggingface.co       ip=10.0.247.96   OK 31936 bytes 0.0s
```

**O DNS resolve normalmente** (`152.3.67.67`), entao nao e problema de
resolucao: o pacote sai e nao volta. O Hugging Face responde na mesma execucao,
logo a rede do Job esta boa — o bloqueio e do lado do AFLOW.

Do host do usuario, no mesmo momento: `200` em 1,0–1,6 s, tres tentativas
seguidas. **O bloqueio e por IP de origem, nao por conta nem por chave.**

IPs de Job observados antes do bloqueio: 54.197.154.154, 3.221.102.88,
54.175.197.129, 13.216.70.222 — todos faixas da AWS. O servidor do Duke
provavelmente bloqueou a faixa inteira depois das rajadas.

### Consequencia

O pipeline `fonte -> HF Job -> Hub` **nao funciona para o AFLOW enquanto o
bloqueio durar**. As opcoes, em ordem de custo:

1. **Esperar o bloqueio expirar.** Bloqueios por faixa costumam ser temporarios
   (horas a dias). Barato, mas sem prazo garantido.
2. **Rodar no host do usuario** e subir para o Hub. O host alcanca o servidor.
   Com o metodo novo (64 estruturas por requisicao), o `nspecies=3` (~3 M) sao
   ~47 mil requisicoes a 0,0585 s/entrada = **~49 h** de maquina ocupada.
3. **Rodar no Kaggle**, que tem IPs diferentes. Precisa testar se o Kaggle
   alcanca o `aflow.org` antes de contar com isso.
4. **Proxy/tunel** para sair por outro IP. Adiciona dependencia e fragilidade.

**O que ja esta no Hub nao se perde**: 18 janelas do `nspecies=1` (36 mil
linhas, 96% com CIF) e o `nspecies=4` completo (8.185 linhas, 100%).

### PENDENCIA: retomar o AFLOW quando o bloqueio expirar

**Tentar novamente em outro dia.** O servidor do AFLOW (`152.3.67.67`) recusa
conexoes dos IPs da AWS usados pelos HF Jobs desde 2026-12-21 ~21:00 UTC.

Estado no momento em que o bloqueio foi confirmado (2026-12-22 01:50 UTC):

```
aflow.org            ip=152.3.67.67   FALHOU 25.1s  <urlopen error timed out>
aflowlib.duke.edu    ip=152.3.67.67   FALHOU 25.0s  <urlopen error timed out>
aflowlib.org         ip=152.3.67.67   FALHOU 25.0s  <urlopen error timed out>
huggingface.co       ip=10.0.245.97   OK 32101 bytes 0.0s
```

O DNS resolve e o Hugging Face responde na mesma execucao, entao a rede do Job
esta boa: o bloqueio e por IP de origem. Do host do usuario o servidor responde
normalmente, o que confirma que nao e bloqueio de conta nem de chave.

**Como retomar**: rodar `scripts/tests/net_test.py` em um Job. Se `aflow.org` voltar a
responder OK, seguir com `scripts/jobs/job_aflow.py` — ele ja usa o metodo novo
(positions_fractional, sem baixar CIF) e fatia paginas com `--shard i/n`.

Pendente de ingestao quando liberar:

| nspecies | entradas | paginas (~64) | tempo a 0,0585 s/entrada |
|---|---|---|---|
| 1 | 40.643 | ~635 | ~40 min |
| 2 | 351.136 | ~5.500 | ~5,7 h |
| 3 | ~3 M | ~47.000 | ~49 h |
| 4 | 8.185 | ~128 | ~8 min |

O `nspecies=4` ja foi ingerido com o metodo antigo (8.185 linhas, 100% de CIF),
mas as partes usam nome diferente (`aflow-ns4-s0of1-part-0000.parquet`) e por
isso nao entraram no canonico consolidado — o consolidador so le o que o script
novo nomeia. Reprocessar com o metodo novo resolve e ainda melhora a qualidade.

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

- `scripts/jobs/job_ingest.py` — uma fonte por Job (`--source`), partes de 20 mil
  linhas em `parts/<fonte>/part-NNNN.parquet`.
- `scripts/jobs/merge_datasets.py` — lê as partes, deduplica por fórmula, resolve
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

## 3.10 Consolidação: onde o tempo vai de verdade (medido 2026-12-22)

Medições feitas com 21 partes reais do repo (99,4 MB, 368.185 linhas) em
`/tmp/bench`, sem tocar no pipeline. Scripts em `/tmp/bench/bench{2..19}.py`.

### 3.10.1 O gargalo não era CPU: era decodificar o CIF

O docstring antigo dizia que a passada 1 era "CPU-bound (decodificar parquet +
pandas)". Está errado em parte. `structure_cif` responde por **78% dos bytes**
de cada parte (3,14 MB de 4,0 MB numa parte de alexandria), e a passada 1 lia a
coluna inteira só para saber se estava vazia.

| etapa | tempo/parte | % |
|---|---|---|
| ler `DECISION_COLUMNS` (com CIF) | 0,46 s | 100% |
| ler as mesmas colunas **sem** CIF | 0,04 s | 9% |
| só decodificar `structure_cif` p/ `binary_length` | 0,44 s | 96% |

Não dá para contornar pelas estatísticas do Parquet: a coluna tem
`has_min_max: False`, então não há como saber se está vazia sem decodificar.
A saída é materializar o booleano no ingest (`has_cif`).

### 3.10.2 O que rendeu e o que não rendeu

| estratégia | tempo (21 partes) | veredito |
|---|---|---|
| 2 passadas, pass1 com CIF (antes) | 1,59 s | baseline |
| **`has_cif` no lugar do CIF na pass1** | **1,07 s** | **−33%, aplicado** |
| 1 passada + dedupe em memória | 1,12 s | neutro **depois** do `has_cif` |
| pass1 sem CIF (score sem o termo +4) | 1,40 s | muda a semântica do score |
| DuckDB 1 passada + `COPY TO` | 2,13 s | pior; estourou OOM com `memory_limit=6GB` |
| `pyarrow.dataset` (leitura paralela) | 0,012 s | ótimo p/ ler, não resolve o dedupe |
| threads (2/4/8) na passada 1 | 0,59–0,62 s | não ajuda — GIL serializa o pandas |
| `ProcessPoolExecutor` | quebrou | `BrokenProcessPool` por memória |
| pandas `groupby` vetorizado | 15,9 s | **12x pior** que o loop Python atual |

Duas armadilhas de "otimização": vetorizar a agregação com `groupby` é mais
lento que o loop Python atual, e trocar para DuckDB é mais lento e mais faminto
de RAM que o caminho pandas.

**A fusão das duas passadas foi medida e descartada.** Antes do `has_cif` ela
dava −22% (1,59 → 1,24 s). Depois do `has_cif` a passada 1 fica barata e a
fusão passa a custar caro: ler tudo de uma vez e guardar as vencedoras locais
(300.075 linhas com CIF, ~3,1 GB de pico) dá 1,12 s contra 1,07 s das duas
passadas. As duas mudanças são redundantes — o ganho vem de não decodificar o
CIF, não de economizar a segunda leitura.

### 3.10.3 O piso real é o download

O repo tem **532 partes, 2,04 GB**. Medido em 161,5 MB de amostra:

| workers | tempo | throughput |
|---|---|---|
| 1 | 107,3 s | 1,5 MB/s |
| 4 | 29,9 s | 5,4 MB/s |
| 8 | 19,1 s | 8,4 MB/s |
| **16** | **17,4 s** | **9,3 MB/s** |

Extrapolando para 2,04 GB: **~23 min single-thread contra ~3,7 min com 16**.
Acima de 16 não ganha. `snapshot_download` já paraleliza, mas o
`max_workers` agora é explícito (`DOWNLOAD_WORKERS = 16`).

Ler direto do `hf://` com DuckDB + httpfs funciona, mas custa **~2 s por
parte de 4 MB** (latência domina, não banda) — só serve para consulta pontual,
não para a passada inteira.

### 3.10.4 Consolidação incremental (o caso de "dataset novo")

Sem índice, adicionar um dataset novo relê as 532 partes. Com o índice
(`/tmp/final/index.parquet`: fórmula → score, parte, linha + agregados de Tc e
fontes), só as partes ausentes do índice entram na passada 1.

**A passada 1 sozinha não bastava.** Ela é barata (1 s para 21 partes) e a
passada 2 domina (15 s), então indexar só a passada 1 dava 1,0x de ganho no
total. A passada 2 também virou incremental: as linhas do canonical cujo
vencedor continua na mesma parte são reaproveitadas, e só as fórmulas cujo
vencedor veio de uma parte nova são rematerializadas do disco. Ler o canonical
(~69 MB) é ~3x mais barato que reler as partes (~99 MB).

Medido de ponta a ponta com as 21 partes reais (mesmas 225.648 linhas nas três
situações):

| rodada | tempo | passada 1 | passada 2 |
|---|---|---|---|
| 1ª (sem índice, `--full`) | 17,6 s | 21 partes | 15 s, rematerializa tudo |
| 2ª (índice completo) | **3,4 s** | 0 partes | 1 s, reaproveita 225.648 |
| 3ª (5 partes novas) | **7,7 s** | 5 partes | 5 s, reaproveita 149.463 / rematerializa 76.185 |

**5,1x** quando nada é novo, **2,3x** quando 5 de 21 partes são novas. O ganho
cresce com o acervo: o custo deixa de ser O(dados totais) e passa a ser
O(dados novos + tamanho do canonical).

O índice preserva fórmulas e agregados (verificado: mesmas 225.648 fórmulas,
`tc_sum`/`tc_cnt`/`sources` idênticos). `--full` ignora o índice e reprocessa
tudo.

O índice é gravado **antes** da passada 2: se a passada 2 falhar, a próxima
execução não paga de novo a leitura das partes já decididas.

### 3.10.5 Compressão

| compressão | tempo (3 partes) | tamanho |
|---|---|---|
| snappy | 0,11 s | 20,9 MB |
| **zstd nível 1** | **0,14 s** | **12,0 MB** |
| zstd nível 3 | 0,20 s | 12,6 MB |
| zstd nível 9 | 0,78 s | 11,3 MB |
| nenhuma | 0,06 s | 65,7 MB |

Nível 1 é o ponto: 43% menor que snappy no mesmo tempo. Nível 9 leva 5,6x mais
para economizar 0,7 MB.

### 3.10.6 O que ficou no código

- `has_cif` (bool) no esquema canônico, preenchido no `ingest.py`; a passada 1
  lê ele e nunca o CIF. Partes antigas sem a coluna caem no caminho caro, que
  continua correto.
- `DOWNLOAD_WORKERS = 16` no `snapshot_download`.
- `ZSTD_LEVEL = 1` nas duas escritas.
- Índice persistido + `--full` (`load_index`/`save_index`).
- Passada 2 incremental: reaproveita do canonical as fórmulas cujo vencedor não
  mudou de parte; escreve em `canonical.tmp.parquet` e renomeia no fim.

### 3.10.7 Armadilhas encontradas ao aplicar

- **`snapshot_download` devolve `str`, não `Path`.** O código antigo fazia
  `Path(local).glob(...)` e funcionava por acaso; ao usar `local / pname` para
  montar o caminho da parte, o `str / str` estoura `TypeError`. Agora `local`
  é convertido para `Path` logo após o download.
- **A escrita da passada 2 tem de ir para um arquivo temporário.** No modo
  incremental o canonical antigo está aberto para leitura; escrever por cima
  dele corromperia a origem. Escreve em `canonical.tmp.parquet` e só renomeia
  depois de fechar o writer.
- **O rename não pode depender de `reuse`.** Na primeira versão o
  `target.replace(pq)` estava dentro do `if reuse`, então o modo `--full`
  terminava sem canonical e estourava `FileNotFoundError` no `pq.stat()`.

### 3.10.8 Consolidação por coluna: `job_merge.py` (2026-12-22)

O `job_consolidate.py` escolhe **uma linha vencedora por fórmula** e descarta as
demais. Isso joga fora propriedade que só a linha perdedora tinha. Medido em 21
partes reais (225.648 fórmulas):

| propriedade | winner-row | merge por coluna | ganho |
|---|---:|---:|---:|
| e_above_hull | 216.925 | 220.127 | +3.202 |
| bulk_modulus | 15.076 | 18.860 | +3.784 |
| shear_modulus | 15.076 | 18.860 | +3.784 |
| eps_static | 35.083 | 39.462 | +4.379 |
| magmom | 128.962 | 130.283 | +1.321 |
| spacegroup | 139.488 | 143.711 | +4.223 |
| band_gap | 190.979 | 190.980 | +1 |

O `job_merge.py` resolve **cada propriedade de forma independente**: para cada
fórmula vale o primeiro valor não nulo na ordem de prioridade das fontes
(`SOURCE_PRIORITY`: mp_dump, mp_toolkit, oqmd_toolkit, alexandria, jarvis_dft,
aflow, gnome, omat24, 3dsc_mp, 3dsc_icsd, foundry, supercon_mdr,
matbench_phonons). A linha continua única por fórmula — o gate exige
`formula_duplicada = 0` — mas o conteúdo é a união do que cada fonte sabe.

**`prop_sources` passou a ser preenchido** (era coluna vazia no
`job_consolidate.py`): `e_above_hull:2;band_gap:4;formation_energy:2;...`, onde
o número é a prioridade da fonte que deu o valor. 100% das linhas.

Duas passadas, com as técnicas de §3.10:

- **passada 1** lê as colunas de propriedade e guarda, por fórmula, o melhor
  valor de CADA propriedade (valor + prioridade) e os agregados de Tc. Estado
  limitado pelo número de fórmulas, não de linhas.
- **passada 2** materializa só o CIF das fórmulas que têm estrutura.

Medido: 23,8 s para 21 partes (225.648 linhas), gate 4/4, saída idêntica em
número de linhas ao winner-row. Incremental: 16,4 s (1,4x) — o ganho é menor
que os 5,1x do `job_consolidate.py` porque a passada 2 do merge ainda relê o
CIF de todas as fórmulas com estrutura.

**Armadilha medida:** `spacegroup` é `large_string`, não número. Contar
`notna()` numa coluna de texto devolve o total de linhas (225.648) e esconde
que 86.160 estão vazias. O número correto do winner-row é 139.488 — o merge
ganha 4.223, não perde 81.937 (o primeiro benchmark que fiz forçou
`to_numeric` e deu um resultado falso).

### 3.10.9 O merge rodou em produção (2026-12-22)

Job `6b2a88a0b24e6835cb5f9b17`, `cpu-upgrade`, 8 min (488 s), 591 partes,
2,53 GB. Saída: 3.717.708 linhas, gate 4/4, parquet 1,02 GB.

**Ganho de preenchimento contra o canonical anterior** (mesmas 3.717.708 linhas):

| propriedade | antes | depois | linhas ganhas |
|---|---:|---:|---:|
| eps_static | 0,9994 | 0,9881 | **+42.010** |
| bulk_modulus | 0,9998 | 0,9934 | **+23.793** |
| shear_modulus | 0,9998 | 0,9934 | **+23.793** |
| e_above_hull | 0,0065 | 0,0047 | **+6.692** |
| debye_T | 1,0000 | 0,9987 | **+4.833** |
| phonon_freq | 1,0000 | 0,9997 | **+1.115** |

`band_gap`, `formation_energy` e `magmom` não mudaram: o valor já vinha da
fonte de maior prioridade, então o coalesce não tinha o que acrescentar.

**Bug encontrado no canonical anterior: o `split` estava vazio.** O
`job_consolidate.py` escreve o parquet na passada 2 (linhas 352–412) e só
calcula os splits depois (linha 452) — e nunca reescreve o arquivo. O
`audit.json` dizia `train 2.023.534 / test 1.441.231 / val 252.943`, mas o
parquet publicado tinha `split = ""` em 100% das linhas (verificado em 20 dos
437 row groups). O `job_merge.py` escreve depois dos splits, então isso está
corrigido: o parquet novo tem `train 2.023.394 / test 1.441.389 / val 252.925`.

**Memória: dict de dicts não cabia.** Medido em 21 partes (225.648 fórmulas):
o estado em dict de dicts deu 2,03 GB de pico e extrapolava para 33 GB em
3,7 M fórmulas — não cabe nos 32 GB do `cpu-upgrade`. Arrays numpy deram
0,37 GB e 6,2 GB extrapolado. O núcleo foi reescrito com arrays: 12 floats por
fórmula custam 96 bytes em array contra ~1,5 KB num dict de dicts. Em produção
o frame final ficou em 5,73 GB.

**Armadilha: `pd.read_parquet(columns=...)` levanta `ArrowInvalid` quando a
coluna não existe.** 477 das 591 partes são anteriores ao `has_cif`; o Job
morreu com `No match for FieldRef.Name(has_cif)`. A leitura agora consulta o
schema antes (`pq.ParquetFile(path).schema_arrow.names`) e pede só o que
existe.

**Fonte `?` no audit:** 18 linhas caíram no bitmask de fontes com prioridade
acima de `N_SOURCES` e viraram `?`. São as do `aflow_debye`, que não está em
`SOURCE_PRIORITY`. Cosmético, mas vale corrigir na próxima.

### 3.10.10 O dataset viewer do Hub quebrou com o merge (2026-12-22)

Sintoma: a página do dataset no Hub abria sem tabela. O `is-valid` dizia
`viewer: true` mas `statistics: false`, e o `first-rows` devolvia:

    External: Scan size limit exceeded: attempted to read 1342798581 bytes,
    limit is 300000000 bytes

**Causa 1 — row group grande demais.** O `to_parquet` do pandas usa
`row_group_size` default de 1.048.576 linhas. Com 1.468 bytes/linha isso dá
~1,4 GB descomprimido por row group, 4,5x acima do limite de 300 MB do viewer.
O arquivo não tem page index (`has_page_index: False`), então o viewer não
consegue fazer random access e precisa ler o row group inteiro.

| row group | linhas | bytes descomprimidos |
|---|---:|---:|
| 0 | 1.048.576 | 1,25 GB |
| 1 | 1.048.576 | 1,33 GB |
| 2 | 1.048.576 | 1,41 GB |
| 3 | 571.980 | 0,87 GB |

**Causa 2 — o viewer varria as 591 partes.** Sem frontmatter YAML no
`README.md`, o viewer indexa todos os parquet do repo: reportava 13.391.856
linhas (canonical + partes) em vez de 3.717.708.

**Correção** (em `scripts/jobs/merge_datasets.py`):

- escrita em blocos com `ParquetWriter` e `ROW_GROUP_ROWS = 20000` — cada row
  group fica em ~24 MB descomprimido (medido: 37 MB no pior caso com 21 partes).
  É o mesmo tamanho que o `ingest.py` usa nas partes (`CHUNK_ROWS`).
- frontmatter no `render_readme`:

      ---
      configs:
      - config_name: default
        data_files:
        - split: train
          path: canonical.parquet
      ---

**Verificado depois do Job `6b2a97c3b24e6835cb5fae77`** (465 s, 186 row groups,
1,05 GB): `is-valid` → `preview: true`, `size` → `num_rows: 3717708`,
`first-rows` devolve 86 linhas com `formula_reduced`, `source` e `split`
preenchidos.

**Regressão:** o canonical anterior (do `job_consolidate.py`) tinha 437 row
groups porque era escrito em blocos via `ParquetWriter` — o viewer funcionava.
O merge trocou por um `to_parquet` único e quebrou.

### 3.10.11 "Fonte de fora" é o dedupe funcionando (2026-12-22)

Dúvida recorrente: uma fonte tem N linhas nas partes e M << N no canonical —
está sub-representada? **Não.** Medido lendo `also_in` das 3.717.708 linhas do
canonical:

| fonte | linhas nas partes | fórmulas no canonical | % do canonical |
|---|---:|---:|---:|
| alexandria | 5.068.744 | 2.959.301 | 79,6% |
| omat24 | 1.171.316 | 706.755 | 19,0% |
| gnome | 554.054 | 554.054 | 14,9% |
| oqmd_toolkit | 1.021.320 | 503.599 | 13,5% |
| mp_dump | 1.295.710 | 106.500 | 2,9% |
| jarvis | 187.804 | 65.321 | 1,8% |
| aflow | 54.277 | 5.970 | 0,2% |

(a soma passa de 100% porque uma fórmula pode vir de várias fontes — é o
`also_in`.)

**A conta fecha exata:** as partes somam 9,67 M linhas; a união de fórmulas
distintas de todas as fontes é **3.717.708** — o número de linhas do canonical,
ao centésimo. O gate exige `formula_duplicada = 0`, então as 5,95 M linhas
absorvidas não são descartadas: ficam registradas em `also_in`, preenchido em
100% das linhas.

O `merge_datasets.py` faz **coalesce por coluna** (§3.10.8): para cada fórmula,
cada propriedade vem da fonte de maior prioridade que a tenha. Não é "linha
vencedora" — é a união do que cada fonte sabe, e `prop_sources` diz qual fonte
deu cada valor.

**Consequência prática:** para "completar" uma fonte, o trabalho é rodar mais
**ingest** (mais partes), não mexer no merge. E duas fontes não têm nenhuma
fórmula nova: `omat24` (0 de 367.112) e `matbench_phonons` (0 de 1.080).
Consolidá-las só reescreve linhas existentes.

**O que realmente faltava (2026-12-22):** o `mp_dump` tinha 9 shards nunca
processados (80–87 e 115). Os 80–87 entraram (80.000 linhas); o 115 tinha CRC de
gzip quebrado na origem e foi recuperado com `scripts/data/recover_shard.py`
(9.982 linhas em 5 partes). O mp_dump agora tem 147 partes, sem índice faltando.

**Armadilha do shard 115:** o formato é diferente do 88. O `output` não tem
`structure`/`bandgap`/`energy_per_atom` — só `ionic_steps` (trajetória de
relaxação), com a estrutura e a energia no **último passo iônico**. E o JSON não
tem `formula_pretty`: o extrator original descartava 100% das entradas
(`formulas reduziveis: 0 de 0`). A fórmula tem de sair da própria estrutura
(`st.composition.reduced_formula`).

### 3.10.12 COD: a fonte experimental e a família `organic` (2026-12-22)

O COD (Crystallography Open Database) entrou: **4.267 fórmulas novas** no
canonical (o total subiu de 3.719.245 para 3.723.512). É a primeira fonte
**experimental** do dataset — as outras são DFT.

**Acesso (medido):** não existe bulk download (`cod-cifs.tar.bz2` dá 404) e a
API `/cod/result?format=json` trunca em ~6 MB e ignora `offset`/`page`. O
caminho que funciona é `result.php?year=YYYY&format=json` (101 anos = 514.527
ids em ~290 s) e depois `/cod/<id>.cif` (8,6 CIF/s com 8 threads; 16 degrada).
Licença **CC0 / domínio público**.

**Amostra aleatória (5.000 ids, seed 42):** 4.788 linhas, **90,4% de fórmulas
novas** — contra 0% do OMat24. Mas 85% (4.060) são **orgânicos** (C+H), e a
maioria é química de cristalografia de moléculas pequenas, não candidato a
supercondutor.

**O bug que a pergunta "por que descartar orgânicos?" expôs:** o
`infer_family` testava `if "O" in elems: return "oxide"` sem checar se é
orgânico. Resultado: **2.750 das 4.060 orgânicas do COD (68%)** e **2.112 no
canonical** foram classificadas como `oxide` — misturando orgânicos com óxidos
inorgânicos no split estratificado e no holdout de família.

**Correção:** `is_organic_formula` (C e H na fórmula) e a família `organic`
**antes** de `carbon` e `oxide` no `infer_family`. Impacto medido no
canonical: **6.145 linhas mudam de família** (2.488 other→organic, 2.112
oxide→organic, 1.545 carbon→organic). Nova coluna `is_organic` (bool) no
esquema canônico.

**Por que manter os orgânicos:** o canonical já tinha 7.300 orgânicos (0,20%) e
**23 deles são supercondutores com Tc** — fulleretos dopados (K3C60, Rb2NaC60)
e grafite intercalado (CaC6, KC8), com Tc de 10 a 30 K. Descartar orgânicos
deixaria o modelo sem ver justamente os supercondutores de Tc mais alta fora
dos cupratos.

**Armadilha:** o `cod` não estava no `SOURCE_PRIORITY` do
`merge_datasets.py` — as 4.267 linhas caíram no bucket `'?'` do audit. Foi
preciso um segundo merge com `"cod": 13, "aflow_debye": 14` (o `aflow_debye`
também estava fora, com 18 linhas).

Estado final do canonical: 3.723.512 linhas, 13 fontes, gate 4/4, família
`organic` com 9.739 linhas, `is_organic` em 37 colunas.

## 4. Estado medido da última execução

**Canonical no Hub** (audit.json de 2026-12-22T19:06:09Z):

```
3.723.512 materiais · 18.077 com Tc (média 20,0 K, máx 294 K)
13 fontes · gate 4/4
família: other 2.176.822 · heavy_fermion 1.188.701 · oxide 278.227
         carbon 27.715 · cuprate 24.668 · ferrite 9.975 · organic 9.739
         chevrel 7.665
label_state: unidentified 3.706.451 · superconductor 14.183
             confirmed_non_sc 2.878
split: train 2.027.847 · test 1.442.183 · val 253.482
tier: A 3.345.834 · B 365.599 · D 12.061 · C 18
```

Preenchimento (ausência): `spacegroup` e `structure_cif` 0%,
`formation_energy` 0,5%, `e_above_hull` 0,6%, `band_gap` 9,9%,
`magmom` 20,1%, `eps_static` 98,8%, `bulk_modulus`/`shear_modulus` 99,3%,
`debye_T` 99,87%, `phonon_freq` 99,97%, `lambda`/`omega_log`/`DOS_EF` **100%**.

Reproduzir (o pipeline vive no Hub, não na máquina local):

```bash
hf jobs uv run scripts/jobs/merge_datasets.py   --flavor cpu-upgrade --timeout 8h --secrets HF_TOKEN   --name merge-canonical --detach --full
```

O `scripts/data/build_dataset.py` é o pipeline local antigo (execução de
2026-12-21, 18.470 linhas) — substituído pelo merge no Hub. Os números dele
estão preservados em `data/processed/audit.json`.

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
- Estrutura do pipeline e gate — `docs/DATASETS.md` §5.5 e §5.6
- Armadilhas de API do MP — observadas em `scripts/fetch_mp.py` e
  `logs/fetch_mp-*.jsonl`
- Medições de consolidação (§3.10) — medidas localmente em 2026-12-22 com 21
  partes reais do repo `Lumazini-Code/delta-supercon` (99,4 MB, 368.185
  linhas); scripts em `/tmp/bench/bench{2..19}.py`. Nenhum número desta seção
  vem de literatura: são medições próprias, reproduzíveis com aqueles scripts.
- Documentação do Parquet sobre estatísticas por row group e column pruning —
  https://arrow.apache.org/docs/python/parquet.html
- Documentação do `snapshot_download` (`max_workers`) —
  https://huggingface.co/docs/huggingface_hub/guides/download
