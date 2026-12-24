# Delta-SuperCon — regras do projeto

## Objetivo

Usar machine learning para descobrir compostos supercondutores e/ou identificar
quais propriedades físicas causam a supercondutividade.

## Regras de trabalho

- **Commits só com permissão do usuário.** Nenhuma alteração é commitada sem
  autorização explícita. Preparar a mudança, mostrar o que mudou e esperar o "ok".
- **Git é a fonte de verdade** para código de treino, scripts de teste e demais
  modificações. Toda mudança relevante vive no repositório.
- **Hugging Face** é o armazenamento de modelos e datasets do projeto. O
  servidor MCP `huggingface` já está registrado na Alpha
  (https://huggingface.co/mcp, auth por Bearer token guardado no Manager) — use
  as tools `huggingface__*`: `hf_fs`/`hf_fs_write` (arquivos e busca no Hub),
  `hub_repo_details`, `create_repo`, `hf_jobs`, `hf_sandbox*`, `hf_whoami`.
- **Kaggle** é onde o treino roda (notebooks/sessões com GPU/TPU). O servidor MCP
  `kaggle` já está registrado na Alpha (https://www.kaggle.com/mcp, auth por
  Bearer token guardado no Manager) — use as tools `kaggle__*` para datasets,
  notebooks, competições e quota de acelerador.
- **Google Colab** é usado para inferência quando a máquina local não suportar.
  O Colab não tem API/MCP gratuito, então a inferência lá é **manual via
  Playwright** (`browser_*`), não por tool dedicada.
- **Suas descobertas** sobre o projeto (estruturas de scripts, descobertas de otimização, etc)
  **devem** ser gravadas neste arquivo (AGENTS.md), para orientar a sempre agir da mesma forma

## Regra de veracidade

Nunca inventar informação. Se houver dúvida sobre um fato específico, buscar
primeiro nas fontes disponíveis — livros do catálogo (`book_list`/`book_read`),
internet (`web_search`), memória de longo prazo, outras fontes confiáveis — e,
se ainda restar dúvida, perguntar ao usuário. Não preencher lacuna com suposição
apresentada como fato.

## Fontes obrigatórias

**Todo número, fato ou decisão técnica anotado nos markdowns precisa da fonte
junto** — URL, DOI, arXiv ou livro+capítulo. Sem fonte, o número não entra.

- Em tabela: coluna `Fonte` ou link na própria célula.
- Em texto: `(Autor, veículo, ano — URL)` na mesma linha ou na seção de fontes
  do documento.
- Número que não foi confirmado na fonte vai marcado como "não confirmado".
- Cada documento (`docs/DATASETS.md`, `docs/PROJECT.md`, `docs/*.md`, `data/raw/RAW.md`,
  `data/samples/SAMPLES.md`) termina com uma seção `## Fontes` com os links.
- Ao atualizar um documento, conferir se a fonte nova entrou na seção.

## Convenções de código

- Comentários e docstrings explicam o motivo técnico e o comportamento, nunca o
  processo que gerou a mudança (sem "plano 3", "o usuário pediu").
- Recursos controlados por variável de ambiente são ativos por padrão (opt-out).
- Registrar descobertas de arquitetura e protocolo neste arquivo conforme forem
  encontradas, para o próximo agente não redescobrir.

## Documentos do projeto

- `README.md` — visão geral do projeto (o ponto de entrada).
- `docs/PROJECT.md` — plano do modelo (two-tower, torre de física sem composição).
- `docs/DATASETS.md` — levantamento das fontes, estado de ingestão e regras de
  curadoria.
- `docs/PIPELINE.md` — o que o pipeline faz, as armadilhas já encontradas, as
  medições de performance e os métodos discutidos que ainda não foram escritos.
- `docs/ARCHITECTURE.md` — estudo de arquitetura do modelo: o que os dados
  permitem hoje, auto-supervisionado vs pré-treino supervisionado, arquiteturas
  candidatas, parâmetros, alvos da loss e decisões em aberto.
- `docs/PREREG.md` — pré-registro do experimento de arquitetura (congelado).
- `docs/VALIDATION.md` — validação de uma descoberta antes de publicar.
- `data/raw/RAW.md` e `data/samples/SAMPLES.md` — inventário dos dados brutos e
  das amostras.
- `data/processed/` é derivado e ignorado pelo Git; versiona-se só a evidência
  (`audit.json`, card `README.md` e `sample.jsonl`). O `audit.json` local é da
  execução antiga (18.470 linhas); o **autoritativo** é o do repo no Hub.

## Logging obrigatório

Todo script precisa de log detalhado e estruturado: é o que permite depurar e
verificar o procedimento — detectar deadlock, travamento silencioso, degradação
em runtime e bug de ordem de execução, que não aparecem como exceção.

- **Use `logging`**, não `print`. Uma linha por evento, com timestamp,
  nível, módulo e mensagem; JSON Lines quando o script for longo ou rodar em
  background (`logs/<nome>-<timestamp>.jsonl`) e o progresso resumido no
  stderr.
- **Nível e conteúdo**: DEBUG (formas/tamanhos, batch, dispositivo, seed),
  INFO (etapa iniciada/concluída, contagens, duração), WARNING (dado faltando,
  valor fora do intervalo, fallback), ERROR (falha com stack trace e contexto).
- **Cada etapa anuncia início e fim** com contadores: linhas lidas/descartadas,
  nº de materiais por família, taxa de ausência por propriedade, época/step,
  loss e métrica, tempo decorrido e tempo restante estimado.
- **Heartbeat / watchdog**: processo longo (mais de ~1 min) emite um INFO
  periódico enquanto avança. Se o heartbeat parar, o processo travou — isso é
  o sinal de deadlock, não a ausência de log.
- **Nunca engula exceção**: `except Exception:` sem log/raise esconde
  degradação. Logue e repropague (ou registre explicitamente o fallback).
- **Identificadores rastreáveis**: nome do dataset/arquivo, versão do
  commit, seed e caminho de saída em toda execução, para o log ligar o
  resultado a uma reprodutibilidade.
- **Sem segredo no log**: tokens, chaves e caminhos sensíveis nunca são
  impressos.
- Checar ao final: o log existe, cobre todas as etapas e permite reconstruir o
  que aconteceu sem rodar o script de novo.

## Como rodar ingestão em escala (HF Jobs)

O dataset real **não passa pela máquina local**: cada fonte é ingerida por um
HF Job que baixa da origem, normaliza e escreve as partes no repo
`Lumazini-Code/delta-supercon` via API. A consolidação é outro Job.

### Autenticação

O token HF vive no Manager da Alpha, não no ambiente. Ler na hora, nunca
imprimir nem gravar em arquivo:

```bash
export HF_TOKEN=$(python3 -c "
import sqlite3, json
c = sqlite3.connect('/home/felipe/.local/opt/alpha-ai/Modules/mcp_manager/db/ava_mcp_servers.db')
a = json.loads(c.execute("select headers_json from mcp_servers where name='huggingface'").fetchone()[0])['Authorization']
print(a.split(' ',1)[1])
")
```

O Job recebe o token por `--secrets HF_TOKEN`; o script lê `os.environ`.

### Esqueleto de um Job

```bash
hf jobs uv run scripts/jobs/job_<fonte>.py \
  --flavor cpu-basic --timeout 8h --secrets HF_TOKEN \
  --name <fonte>-<variante> --detach
```

- `--detach` devolve o id na hora; sem ele o comando fica preso ao Job.
- Os argumentos do script vêm **depois** do nome do arquivo; os do `hf jobs`
  antes. `--verbose` tem de vir antes do subcomando.
- O script precisa do cabeçalho PEP 723 (`# /// script` + `dependencies`) —
  `uv run` no Job instala a partir dele, sem `pip install`.
- `/data` é reservado para artefatos do Job; volumes de dataset/model/space são
  **read-only**, então a escrita no repo é sempre por `create_commit`.

### Flavor: escolher pelo gargalo, não pelo tamanho

| gargalo | flavor | por quê |
|---|---|---|
| memória (payload grande por registro) | `cpu-basic` | 16 GB; `cpu-upgrade` só tem 32 GB e custa 3× |
| CPU (parse/transformação) | `cpu-basic` | o parse é single-thread; 8 vCPU não ajudam |
| rede (download de muitas URLs) | `cpu-basic` | o limite é do servidor remoto, não da CPU |

**`cpu-basic` (2 vCPU, 16 GB, US$ 0,01/h) resolve quase tudo.** `cpu-upgrade`
(8 vCPU, 32 GB, US$ 0,03/h) só compensa se o trabalho for de fato paralelo em
CPU — o que, medido, nunca foi o caso aqui.

### Regras de memória e paralelização

1. **Medir a memória antes de paralelizar.** `json.loads` de um shard de 16,6 MB
   comprimido deu 1,4 GB de RSS; extrapolado para 156 MB, ~13 GB. Se o dict
   descomprimido não cabe com folga, não paralelize.
2. **Detectar a cota real do cgroup, não `os.cpu_count()`.** Dentro do Job ele
   devolve os cores do **host** (16 no `cpu-basic`, 64 no `cpu-upgrade`), não a
   cota do flavor. Ler `/sys/fs/cgroup/cpu.max` (v2) ou
   `cpu.cfs_quota_us`/`cpu.cfs_period_us` (v1).
3. **Lote fixo, nunca adaptativo para cima.** O teto existe para limitar a
   memória total em voo (`workers × batch_size`).
4. **Processos para CPU, threads para rede.** O GIL serializa pandas; threads
   só ganham quando a espera é de socket.
5. **Mais threads que vCPU piora.** No `cpu-basic` (2 vCPU), 16 threads foram 2×
   mais lentas que 8. A regra é `workers ≈ 4 × vCPUs`.
6. **Escrever em blocos para disco.** Manter o DataFrame inteiro e depois fazer
   `df[keep]` duplica a memória e estoura o flavor. `ParquetWriter` por bloco
   mantém o pico no tamanho de um bloco.

### Janelas e retomada

Cada janela vira **um commit**, então uma interrupção custa no máximo uma
janela. O nome da janela é determinístico a partir do índice, o que torna a
retomada uma checagem de existência no Hub (`--skip-existing`).

O Hub limita a **256 commits por hora** por repositório: usar `create_commit`
com várias operações de uma vez, não um commit por arquivo.

### Armadilhas que custaram execução

- **Upload de arquivo único grande (77 MB) estagna sem erro.** Fatiar em partes
  de 20 mil linhas resolve.
- **Um membro corrompido não pode derrubar o Job.** Capturar a falha por item,
  logar com o nome e seguir. O membro idx 88 do MP dump tem CRC de gzip
  quebrado na origem e matou 110 shards.
- **`snapshot_download` devolve `str`, não `Path`.** Converter logo após.
- **`zstd` nível 1** é o ponto: 43% menor que snappy no mesmo tempo. Nível 9
  leva 5,6× mais para economizar 0,7 MB.
- **Não vetorizar a agregação por fórmula.** `groupby` foi 12× mais lento que o
  loop Python; DuckDB foi mais lento e mais faminto de RAM.
- **`structure_cif` é 78% dos bytes** de cada parte. Ler a coluna só para saber
  se está vazia custa 96% do tempo de leitura: materializar `has_cif` (bool) no
  ingest e ler só ele.

### Verificar antes de declarar sucesso

1. `hf jobs inspect <id> --format json` → `status.stage` tem de ser `COMPLETED`.
2. `hf jobs logs <id>` → procurar `concluido`, `Killed`, `Traceback`.
3. Ler a parte de volta do Hub e conferir contagem e preenchimento das colunas.
4. `audit.json` → `gate` sem nenhuma entrada com `ok: false`.

### Bloqueio por IP de origem

O servidor do AFLOW recusa conexões dos IPs da AWS usados pelos Jobs
(`Connection timed out`, não `DB Fail`). O DNS resolve e o Hugging Face responde
na mesma execução, então o bloqueio é do lado remoto. `scripts/tests/net_test.py`
reproduz o diagnóstico de dentro de um Job. Quando isso acontecer, registrar a
pendência e seguir para outra fonte — não insistir.

### COD (Crystallography Open Database): taxa degrada com o tempo

Medido nos 5 shards de 2026-12-22/23 (Jobs `6b2af458..6b2af461`, `--shard i/5`, 8 threads cada):

- A taxa de CIF cai ao longo da execução: a 1ª janela fechou em **4253 s** (~4,7 CIF/s)
  e a 3ª já estava em **~1,1 CIF/s** (18000/20000 em 19299 s no shard 0) — por isso
  os 3,3 h esperados viraram **8 h** e o Job bateu o timeout de 8 h em ERROR.
- O motivo é **contenção/proteção do servidor** do COD: cair de 4,7 para 1,1 CIF/s é
  o mesmo padrão de "o servidor derruba a conexão sob rajada". Sonda local de
  8 conexões em 2026-12-23 09:37 deu **~3,2 CIF/s** (10 de 64 falharam), ou seja o
  servidor está vivo, só lento quando 40 conexões (5 shards × 8) martelam junto.
- A taxa de falha também piora dentro da janela (0,4% no começo → 3,5% no fim).
- **Todo progresso é durável por janela**: cada janela vira um commit
  `parts/cod/part-sNN-XXXX.parquet`. Dos 5 shards, 10 janelas ficaram no Hub
  (2 por shard) = **199.432 linhas** (mais a amostra `part-0000` de 4.788;
  total das partes COD = 204.220). Cada shard tem ~105,6 mil ids, então foram
  feitos 2 de ~6 janelas por shard (~38% dos 528.022 ids). A 3ª janela de cada
  shard (~17–18 mil linhas já baixadas) se perdeu.
- **Retomar com `--skip-existing`**, e com menos workers/shards por Job
  (ex.: 2 shards × 4 threads) para não derrubar a taxa — o servidor cobra por
  conexão concorrente.

### COD: o gargalo real é o handshake TLS (medido 2026-12-23)

- A 2ª tentativa (5 Jobs × 2 threads) deu **~5,4 s por CIF** (2000 CIFs em
  10.839 s) — pior que os 8 h da 1ª. Medindo separadamente (§ abaixo):
  o TCP ao COD fecha em 0,23 s e o **TLS leva 4–7 s** (controle no
  huggingface.co: 0,03 s). O `fetch()` usava `urllib.request.urlopen`, que abre
  **conexão TLS nova a cada CIF** — a taxa virava handshake, não dado.
- Medido no mesmo servidor, 2 threads: urllib (conexão nova) **0,16 CIF/s**;
  keep-alive **2,83 CIF/s** (40/40, zero falha). **~14×**.
- **Corrigido em 2026-12-23**: `fetch()` agora usa um
  `http.client.HTTPSConnection` por thread (thread-local, com `_drop_conn()` no
  erro), e `WINDOW` caiu para 5000.
- **O nome da parte passou de índice para OFFSET** (`part-sNN-000000.parquet (offset)`).
  Com janela nova, o índice antigo apontaria para outra faixa de ids e o
  `--skip-existing` pularia faixas nunca baixadas. O código também checa o nome
  legado (`part-sNN-0000.parquet`, índice na janela de 20 mil) para pular o que
  já existe.
- **Lição geral**: ao medir taxa de download, separe `time_connect` de
  `time_appconnect` (`curl -w`) antes de culpar o servidor.
- **Medido depois do fix (5 Jobs × 2 threads, janela 5000, 5h30)**: a taxa
  **não degrada** — oscila. 60 janelas fecharam com **3,21 CIF/s por shard**
  (~25× o 0,18 da 2ª tentativa), alternando janelas rápidas (~950–1100 s ≈
  4,5–5 CIF/s) e lentas (~2200–3200 s ≈ 1,6–2,3 CIF/s). As lentas são
  **simultâneas nos 5 shards** (mesmo índice de janela, spread de 27–203 s
  dentro de 1000–3000 s) — logo a oscilação é do **servidor**, não da nossa
  concorrência, e não há deadlock. Duração correlaciona com falhas (r = 0,65).
- 5 Jobs × 2 threads (10 conexões) é estável: 300 mil CIFs em 5h20, sem
  timeout. Não reduzir mais.

## O canonical já usa o máximo de cada dataset

Antes de concluir que uma fonte está "de fora" do banco principal, conferir se
não é só o dedupe funcionando. Medido em 2026-12-22:

- As partes somam **9,67 M linhas**; o canonical tem **3.717.708** — exatamente
  o número de **fórmulas distintas** na união de todas as fontes.
- O gate exige `formula_duplicada = 0`: uma linha por fórmula. As linhas
  absorvidas não são descartadas, ficam registradas em `also_in` (preenchido em
  100% das linhas).
- O `merge_datasets.py` faz **coalesce por coluna**: para cada fórmula, cada
  propriedade vem da fonte de maior prioridade que a tenha. Não é "linha
  vencedora" — é a união do que cada fonte sabe, e `prop_sources` diz qual
  fonte deu cada valor.

Ou seja: uma fonte com menos linhas no canonical do que nas partes não está
sub-representada — ela contribuiu com o que tinha, e o resto foi absorvido por
fórmulas que outra fonte já trazia. Para "completar" uma fonte, o trabalho é
rodar mais **ingest** (mais partes), não mexer no merge.

Consequência prática: `omat24` e `matbench_phonons` não têm **nenhuma** fórmula
nova (0 de 367.112 e 0 de 1.080). Consolidá-los só reescreve linhas existentes.

## Merge canonical: o CIF não pode passar pela RAM nem pelo disco

O COD trouxe 81 partes com **106,2 GB de `structure_cif` descomprimido**
(210 KB por linha, mediana 33 KB, máximo 22 MB; o resto do repo soma 12 GB).
Isso quebrou o `merge_datasets.py` de três formas, na ordem em que apareceram:

1. **OOM no `cif_map`** — o dicionário `{formula: texto_cif}` da passada 2
   passava dos 32 GB do `cpu-upgrade` (morreu com 2,97 M entradas) e também dos
   **124 GB do `cpu-xl`** (`hf jobs hardware --format json` mostra 124 GB, não
   1 TB — conferir antes de escolher flavor).
2. **OOM com um `ParquetWriter` por balde** — centenas de baldes abertos, cada
   um bufferizando um row group de CIF (~100 MB) → 32 GB de novo. Gravar balde
   com `open(..., "ab")` + close por lote não segura memória.
3. **Storage estourado (50 GB)** — `snapshot_download` de todas as partes (33 GB)
   mais os CIFs em disco (106 GB crus, ~28 GB comprimidos) passam do limite do
   flavor. O Job foi cancelado por storage, não por RAM.

**O desenho que funciona** (medido 2026-12-23, Job `6b2c36f0`):

- ler as partes **em streaming do Hub** (`HfFileSystem().open`), sem snapshot;
- passada 2 grava o CIF em **baldes comprimidos (zlib nível 1, ~3,3×)** e os
  **apaga** depois que a escrita consome o balde;
- o bloco do canonical é dimensionado por **bytes de CIF** (`CIF_ROW_BUDGET` =
  150 MB), não por linhas: o viewer do Hub recusa row group acima de 300 MB e
  com 210 KB/linha 20 mil linhas dariam ~4 GB;
- **`pa.default_memory_pool().release_unused()` + `gc.collect()` depois de cada
  parte**: o pyarrow guarda o row group decodificado (~3 GB no COD) e não
  devolve sozinho — sem isso a RAM do Job subiu de 9 a 24 GB em 10 partes. Com
  o release, o processo fica em 4–6 GB.

Lição geral: antes de mexer no flavor, medir o **bytes descomprimido por linha**
do dado novo — o OOM não estava no número de linhas, estava no tamanho do
`structure_cif` do COD.

### A solução (2026-12-23): canonical em SHARDS commitados um a um

Os baldes de CIF em disco também não cabem: o CIF vencedor soma ~100 GB crus
(~35 GB comprimido) e o Job foi **evicted por storage (50 GB)** na parte
437/692, com os baldes cheios antes de a escrita começar. Ler as partes em
streaming não grava disco (conferido: delta de 0 MB em ~/.cache e /tmp).

O jeito que roda: o canonical virou `canonical/part-NNNN.parquet`, **um shard
por vez, commitado e apagado do disco na hora** — mesmo padrão do ingest do
COD. O shard agrupa as linhas pela **parte de origem do CIF** (`cif_part`),
lida uma vez em streaming; as linhas da parte saem com o CIF embutido.
O corte é por **bytes de CIF** (`SHARD_BYTES` = 1,2 GB), não por linhas: um
shard por parte daria 692 commits (o Hub limita a 256 commits/hora).

Cuidados que a execução confirmou:
- o row group do canonical fecha por `CIF_ROW_BUDGET` (150 MB) e não por
  linhas — o viewer do Hub recusa acima de 300 MB e com 210 KB/linha 20 mil
  linhas dariam 4 GB;
- `pa.default_memory_pool().release_unused()` + `gc.collect()` por parte
  mantém a RAM em 10–16 GB (o pool guarda o row group decodificado do COD);
- o script apaga o layout antigo no Hub (`canonical.parquet` e shards de
  execuções anteriores) antes de escrever, senão o viewer vê dois conjuntos;
- o frontmatter do README aponta `path: canonical/*.parquet`.

### Split do canonical: coluna vs split do load_dataset

O canonical tem a coluna `split` (train/val/test), mas o frontmatter do card
declarava **um** split só (`split: train` -> `canonical/*.parquet`), então
`load_dataset` devolvia tudo em `train` e o test/val só apareciam filtrando a
coluna. Corrigido em 2026-12-24 (para valer no próximo merge):

- `_emit` reparte o buffer por `split` e grava `canonical/<split>/part-NNNN.parquet`
  (os três arquivos vão num commit só — um commit por split triplicaria a
  contagem contra o limite de 256 commits/hora do Hub);
- o frontmatter declara os três splits: `train` -> `canonical/train/*.parquet`,
  `val` -> `canonical/val/*.parquet`, `test` -> `canonical/test/*.parquet`;
- a coluna `split` continua no dado (é o que o treino filtra) e o nome do split
  no frontmatter é `val`, igual ao valor da coluna.

## JARVIS: omega_log sai de `modes` (medido 2026-12-24)

O `jdft_3d-9-24-2025.json` (93.902 registros, já em `data/raw/jarvis/`) traz
`modes` — frequências de fônon no Γ, em cm⁻¹ — para 13.910 materiais.
`omega_log = exp(mean(ln ω))` sobre os modos positivos dá **13.836** fórmulas
(mediana 152,9 cm⁻¹ ≈ 220 K). É **proxy** (Γ-only, enviesado para cima), não
valor DFPT; modos negativos (instabilidade dinâmica) são descartados.

Dois bugs achados no caminho, corrigidos:
- `ROOT = Path(__file__).resolve().parents[1]` no `ingest.py` apontava para
  `scripts/` desde que o arquivo foi para `scripts/jobs/` — é `parents[2]`.
- `upload_part` apagava as partes antigas só no disco local: o `part-000`
  único ficava no Hub junto com os `part-0000..N` novos e o merge lia as duas
  versões. Agora apaga no Hub o que não foi regravado.

## JARVIS edos_pdos: DOS_EF (medido 2026-12-24)

O figshare 14745327 (154 MB, zip com JSON de 55.659 registros: jid, atoms,
edos_up de 300 pontos, pdos_elast) dá a coluna `DOS_EF`, que estava 100%
ausente. Figshare bloqueia o IP local (403) — o ingest roda em HF Job.

A grade de energia **não vem no arquivo**. Medida contra o XML do JARVIS
(JVASP-90856, 5000 pontos): `edos_up = interp(linspace(-5, 9.95, 300))` com
correlação 1.0000; **E_F cai no índice 100** (0.0 eV).

O `edos_up` é normalizado pelo **NELECT** (nº de elétrons): a soma do array
bate com 2×integral do DOS spin-up até E_F em 13 de 20 materiais (razão
1.000–1.002); em 2 spin-polarizados a razão é 0.5 (o arquivo traz só o
spin-up) e em 5 é 0.89–0.97 (versão diferente do XML). O valor gravado é o
DOS em E_F (índice 100), não o array inteiro.

Fonte `jarvis_edos` em `job_ingest.py`; prioridade 16 no merge
(`N_SOURCES` subiu de 16 para 17 — o bitmask de fontes estava lotado).

## phonondb.org: debye_T e phonon_freq (medido 2026-12-24)

API JSON aberta (NSF, atualizada 2026-11-13): **4.000 materiais**, 71.997
escalares. A lista (`/api/materials?limit=200&offset=N`) **não traz os
escalares** — eles vêm do detalhe (`/api/materials/<id>`), ~0,65 s cada,
então são 4.000 requisições (~2 min com 8 threads). Não há endpoint bulk
(todos dão 404). O CIF sai em `/api/materials/<id>/cif` (3,5 KB cada).

Escalares úteis: `debye_temperature` (K), `max_frequency` (THz),
`gruneisen`, `kappa_total` (W/m/K), `average_lifetime` (ps). O canonical
guarda `debye_T` (K) e `phonon_freq` em **cm⁻¹** (como o matbench_phonons,
que vai até 3643): 1 THz = 33,35641 cm⁻¹.

Resultado: 4.000 linhas, `debye_T` e `phonon_freq` preenchidos em 4.000/4.000,
CIF em 4.000/4.000, 3.562 fórmulas únicas. Fonte `phonondb` em
`job_ingest.py`, prioridade 17 no merge (`N_SOURCES` 17 → 18).

**Bug corrigido no caminho**: o `CANONICAL_COLUMNS` do `job_ingest.py` não
tinha `has_cif`, então o `finalize_part` (que devolve `df[CANONICAL_COLUMNS]`)
descartava a coluna — e o merge lia `structure_cif` inteiro na passada 1, o
que o próprio código diz para evitar. As partes de `jarvis_edos` e
`phonondb` saíram sem a coluna e foram regeradas.

## MP Phonon Database v1.1 (Zenodo 20196565): debye_T e phonon_freq

**88 arquivos** (79,18 GB): 87 tars por faixa de mp-id + `manifest.tsv`
(`tarball, range_start, range_end, mp_id_count, size_bytes, sha256`), 26.413
materiais. Zenodo bloqueia o IP local (403) — só via HF Job.

Cada tar traz `data_share_V3/mp-<id>/06_harmonic_phonons/` com
`summary.json.gz` (os escalares), `thermal_properties.yaml.gz`,
`total_dos.dat.gz`, `FORCE_CONSTANTS.gz`, `POSCAR.gz`, PDFs.

Escalares do `summary.json.gz`: `max_frequency` (THz), `debye_temperature`
(K, **só quando não há modo imaginário** — 11/43 na amostra),
`e_above_hull`, `symmetry.number`, `has_imaginary_modes`,
`predicted_phonon_stable`. `max_frequency` vem em THz (estáveis: 4,5–14 THz)
→ `phonon_freq` em cm⁻¹ (×33,35641).

**Taxa medida** (HF Job, cpu-basic): 1 conexão 2,5 MB/s; 4 → 3,2 MB/s;
8 → 5,1–5,6 MB/s. 79 GB a 5 MB/s ≈ **4,3 h** (cabe no timeout de 8 h).
Range request funciona (206) mas **429 sob rajada** (8 conexões + range
simultâneos). O tar é lido em **streaming** (`tarfile mode "r|"`) e só o
`summary.json.gz` é extraído — os 79 GB nunca tocam o disco.

Fonte `mp_phonon` em `job_ingest.py`, prioridade 18 no merge
(`N_SOURCES` 18 → 19).

## Merge: pressure_GPa, familia hydride e proveniencia do Tc (2026-12-24)

Três correções no `merge_datasets.py` (commit `776e742` + `50f4ee9`):

- **`pressure_GPa` era 100% NaN** (0 de 4.098.095 linhas), embora as partes do
  SuperCon tragam 22 linhas `measured`. Causa: a coluna não estava em
  `DECISION_COLUMNS` nem em `NUMERIC_PROPS`, e o `to_frame` escrevia
  `np.nan`/`"absent"` fixo. Agora é lida na passada 1, coalescida pelo maior
  valor (com prioridade da fonte) e o `pressure_state` sai de
  `pressure_GPa > 0` — mesma regra do ingest: `measured` / `ambient`
  (supercondutor sem pressão medida) / `absent`. O `to_frame` não tem
  `label_state` ainda (o consolidate o cria depois do filtro de Tc
  implausível), então usa `cnt > 0` e o consolidate recalcula no fim.
- **Família `hydride`** em `infer_family` (H sem C e sem O): sem ela LuH,
  LaH10 e H3S caem em `other` e o split por família não consegue escondê-los.
  H2O fica em `oxide`. Medido: **211.963 fórmulas** no grupo (5,2% do
  canonical), das quais só **108 são supercondutoras**. A regra entrou também
  em `ingest.py` e `job_ingest.py`.
- **`prop_sources` agora registra `Tc_K:<prio>` e `pressure_GPa:<prio>`**:
  o campo `source` é a fonte de maior prioridade que contribuiu *qualquer*
  coisa, não quem deu o rótulo.

Também apagada a `parts/supercon/part-000.parquet` duplicada (contida em
`part-0000`/`part-0001`; o merge lia o SuperCon duas vezes).

Contexto dos hidretos: o SuperCon MDR **exclui hidretos de alta pressão** por
desenho (0,05% de pressão preenchida na fonte bruta: 16 de 33.458 linhas). No
canonical há 930 supercondutores com H, mas Tc>150 são só 2 linhas e Tc>100
são 263 (36 com CIF).

## SCQuest (MaterialsAtlas): lambda, wlog_K, pressure_GPa e Tc ate 473 K (2026-12-24)

Achado ao procurar dados de pressão e alta Tc. **API pública aberta**, sem
login: `https://materialsatlas.org/scquest/api/structures` (lista, 100 por
página, 525 páginas) e `/api/structures/<id>` (detalhe, com os registros).
`/api/stats`: 52.459 grupos de material, 58.357 resultados de Tc, 66.128
registros de fonte, Tc 0–473 K, **pressão 0–600 GPa**.

Campos do registro (medido em 371 registros de 200 grupos): `Tc_K` 89%,
`pressure_GPa` 89%, **`lambda_value` 46,6%**, **`wlog_K` 44,7%**,
`mu_star` 28%, `h_fraction` 54%, `spacegroup_number` 70%,
`geometry_cif` 46%, `ref_dois` 96%. No subconjunto Tc>=150 (319 grupos, 574
registros): λ 46,7%, ω_log 45,5%, pressão 90,9%.

É o único banco aberto encontrado com **λ e ω_log em escala** (o buraco que o
plano dizia não existir): 46% de ~58 mil resultados de Tc. Coleções de
hidretos: `Wines2024_ALIGNN_hydrides` (108), `Belli_ternary_2025` (39),
`LaSc2H24_survey` (25), `Superhydra_prototypes` (5), `highTc_2021_2026` (5).

**Limites**: o CIF (`/scquest/cifs/<id>.cif`) e o `api/export.csv` exigem
login (401) — a estrutura não vem aberta, só os escalares. `Tc_kind` é
`calc` em 402 de 550 registros (73%), `exp` em 61 (11%) e vazio em 87;
`mechanism` é `unknown` em 547 de 550. Rate: 200 detalhes em 13,8 s com 8
threads (14,4 req/s) → 52.459 grupos ≈ 1 h.

## SCQuest: como autenticar (2026-12-24)

O login do MaterialsAtlas **não é cookie** — é um Bearer token guardado no
`localStorage` do navegador, chave `mtoolbox.authToken` (43 chars). O
contexto do Playwright não herda a sessão do Chrome do usuário (2040 cookies,
nenhum do materialsatlas), então o caminho é ler o token do navegador logado:

```
playwright.browser_evaluate -> localStorage.getItem('mtoolbox.authToken')
```

e passar ao Job como `--secrets SCQUEST_TOKEN`. Com ele funcionam
`/scquest/cifs/<id>.cif` e `/scquest/api/export.csv`; sem ele, só a lista e o
detalhe (que já trazem os escalares).

Limites do export: **1.000 linhas por chamada** (acima disso 400 "More than
1,000 results match"); `page`/`limit` são ignorados, então a partição é por
filtro (`tc_min`/`tc_max`, `kind`, `family`, `p_min`). A lista dá 100 por
página (525 páginas) e o detalhe ~14 req/s com 8 threads → 52.459 grupos em
~1 h.

## Viewer do Hub: filtro quebrado por tamanho (2026-12-24)

O filtro do dataset viewer do Hub **não funciona** no canonical: o endpoint
`/filter` devolve **503 "the dataset index is loading"** em 100% das
tentativas (4/4, ~20 s cada). O `/statistics` responde 200 mas com
`partial: true` e `num_examples: 2.651.247` de 4.098.095 — o índice nunca
termina de carregar. `first-rows`, `parquet` e `size` funcionam (0,2 s).

Não é exclusivo do nosso dataset: `stanfordnlp/imdb` deu 200/200/503 em três
tentativas seguidas, então o serviço está instável de forma geral — mas no
nosso caso é permanente, porque o índice é grande demais (25,9 GB de parquet,
99,9 GB em memória, 40 shards).

**Saída**: página própria em `preview/supercon-curado/` (aba Artefatos) com os
14.183 supercondutores (Tc > 0) em `data.js` (1,6 MB, colunar) e filtro no
cliente por fórmula, família, fonte, tier, CIF, Tc e nº de propriedades
preenchidas. Números conferidos contra o audit: 4.547 com CIF, 1.568 tier A,
926 com ≥7 props, 2 com Tc > 150.

## SCQuest: cota DIARIA de CIF (2026-12-24)

O endpoint `/scquest/cifs/<id>.cif` tem **cota diária por conta**: ao estourar
devolve **HTTP 429** com `{"error": "Daily CIF export limit reached; resets at
00:00 UTC", "remaining": 0}`. Lista, detalhe e `/api/me` continuam 200 — o
limite é só do CIF.

O `_scq_get` fazia 3 retries com backoff em 429: com 23.489 CIFs o Job ficou
1h50 sem log (NET I/O 0) e morreria no timeout sem gravar nada. Corrigido:
429 falha na hora e a fase de CIF para, gravando os escalares (lambda,
omega_log, pressure_GPa, Tc) que não dependem da cota. Para pegar os CIFs,
rodar de novo depois das 00:00 UTC.

## Merge 2026-12-24 (Job 6b2d4347): 4.102.650 linhas, 120 shards

50 min em cpu-upgrade. Passada 1: 701 partes → 4.102.650 fórmulas (eram
4.098.095, +4.555). Passada 2: 4.086.169 CIFs. Escrita: 120 shards em
canonical/{train,val,test}/ (o split virou diretório, frontmatter com os três).

Fontes novas no canonical: `mp_train` 47.097, `uci` 3.070, `scquest` 1.483,
`phonondb` 2. `mp_phonon` e `jarvis_edos` **não aparecem em `source`** — o
campo é a fonte de menor prioridade numérica que contribuiu qualquer coisa, e
as fórmulas deles já existem em mp_dump/mp_train; as propriedades entraram
pelo coalesce (debye_T 0,12% → 0,39%, phonon_freq 0,03% → 0,59%).

| propriedade | preenchida | antes |
|---|---|---|
| DOS_EF | 39.828 (0,97%) | 0% |
| omega_log | 32.615 (0,79%) | 0% |
| lambda | 23.119 (0,56%) | 0% |
| phonon_freq | 24.122 (0,59%) | 0,03% |
| debye_T | 15.973 (0,39%) | 0,12% |
| pressure_GPa | 777 (0,02%) | 0 (bug) |

`pressure_state`: measured 777, ambient 17.716, absent 4.084.157.
`family`: hydride 169.816 (nova). Supercondutores: 17.826 (eram 14.183).
tc_stats: 21.686 com Tc, média 26,8 K, máx 294 K. Gate 4/4 ok.
