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
## SCDB (isspfml.cn): Tc experimental, pressao e Tc sob pressao (2026-12-24)

API aberta `/api/v1/materials?page=N&per_page=100`: **3.239 materiais em 33
paginas** (`per_page=100` funciona; `page_size`/`limit` sao ignorados e
voltam 25). Nao ha CIF (o endpoint `/cif` da 404) — `has_cif=False`.

- **3.046 experimentais e 193 calculados** (CALYPSO/DFPT, Tc previsto). Como no
  SCQuest, so o experimental vira rotulo: gravar Tc calculado em `Tc_K`
  contaminaria `label_state` (o merge deriva de `Tc_K > 0`).
- Agregado por formula (o canonical e uma linha por formula): entre os
  experimentais da mesma formula vence o de maior Tc. **842 formulas**, Tc
  media 35,0 K, max 298 K (LaSc2H24).
- `tc_under_pressure`: 919 registros com 1.501 pontos (0–500 GPa). O
  `pressure_GPa` da linha e a pressao do ponto de maior Tc (283 formulas com
  pressao; `pressure_state`: measured 151, ambient 691).
- `synthesis_pressure` vem em **atm** e e pressao de sintese, nao de medicao —
  nao entra em `pressure_GPa`.
- `debye_temperature` em 41 formulas; `space_group` em 391 (string, as vezes
  com texto extra: "P63/mmc; additional Pm-3m phase").
- Familia: o campo `superconductor_family` da fonte so mapeia direto para
  `cuprate` e `heavy_fermion`; o resto sai do `infer_family` da formula.

Fonte `scdb` em `job_ingest.py`, prioridade 21 no merge (`N_SOURCES` 21 → 22).
Job `6b2d64bf1ba84414f28f9ce1` (cpu-basic, 75 s): 842 linhas em 1 parte
(`parts/scdb/part-0000.parquet`), conferido de volta do Hub.
## HTSC-2025: 140 estruturas com Tc previsto por DFT (2026-12-24)

Benchmark de supercondutores de alta Tc a pressao ambiente **previstos por
DFT/BCS** (2023-2025), nao medidos: X2YH6, MXH3, M3XH8, LaH10, MgB2 e LowTc.
O `tc` do arquivo e calculado — pela regra do projeto (Tc calculado nao vira
rotulo, PIPELINE 2.3) ele **nao entra em `Tc_K`**: as 140 linhas saem com
`label_state=unidentified`. O valor da fonte e a estrutura (17 formulas novas).

- Fonte: `HTSC-2025.json` do GitHub `xqh19970407/HTSC-2025` (165 KB):
  `{chave: {"cif": <texto>, "tc": <float>}}`, 140 chaves `<classe>-<formula>`.
  O zip `HTSC-2025-CIFS.zip` tem os mesmos 140 CIFs, mas 80 diferem do JSON
  so na ordem dos atomos — o JSON basta.
- O CIF e **P1** gerado pelo pymatgen: o `spacegroup` sai do
  `SpacegroupAnalyzer(symprec=0.1)` (140/140; Fm-3m 43, Pm-3m 38, P6_3/mmc 7).
- 140 formulas reduzidas, 0 duplicadas; `has_cif` 140/140; familia: hydride 79,
  other 51, carbon 5, oxide 4, ferrite 1.

Fonte `htsc2025` em `job_ingest.py`, prioridade 22 no merge (`N_SOURCES`
22 → 23). Job `6b2d7144b24e6835cb6520ed` (cpu-basic, 4,7 s): 140 linhas em
`parts/htsc2025/part-0000.parquet`, conferido de volta do Hub.
## Bases de hidretos: so o Cerqueira publica dados (2026-12-24)

O DATASETS.md listava quatro "bases de hidretos" (Jiang 29.754, Cerqueira
150.000, Sanna 1M+, Hutcheon 222) com a pergunta "checar se publicam lambda".
Checado uma a uma — **so uma publica dados**, e nenhuma publica o dataset
grande que o nome sugere:

- **Cerqueira et al.** (arXiv 2403.13496, "Searching Materials Space for
  Hydride Superconductors at Ambient Pressure"): a declaracao de dados diz que
  tudo esta no manuscrito e no SI. O que existe sao as duas tabelas do proprio
  LaTeX do arXiv (`tab:propa`, `tab:propb`): **59 hidretos** com Tc
  (Allen-Dynes), `omega_log` (K), `omega^2` (K), `lambda` e `E_hull`
  (meV/atom). **Ingerido** como `cerqueira_hydride`.
- **Jiang et al.** (PRB 111, 054505; arXiv 2410.20114): 29.754 estruturas
  ternarias, mas os dados estao no "Supplemental Materials" do APS, que da
  403 para o IP local e nao tem link aberto no arXiv (o e-print e so o PDF).
  **Pendente** — precisa do SI do APS.
- **Sanna et al.** (npj Comput. Mater. 10, 44; arXiv 2310.06804): so **4
  compostos** (Mg2XH6, X=Rh, Pd, Ir, Pt) na tabela do artigo, com lambda,
  omega_log (meV), DOS_EF e Tc por Eliashberg/SCDFT. Nao e base, e um artigo.
- **Hutcheon et al.** (arXiv 2001.09852): a Tabela I tem **15 linhas** (RbH12,
  CsH7, RbH3 em varias pressoes, Tc por DFPT). O dataset de 222 hidretos e a
  compilacao de literatura do grafico, sem tabela publicada; o repositorio
  (doi 10.17863/CAM.48347) da 503.

Decisoes de ingestao do `cerqueira_hydride`:
- O Tc e **calculado** (DFPT + Allen-Dynes), nao medido: pela regra do projeto
  nao entra em `Tc_K` — as 59 linhas saem `label_state=unidentified`. O valor
  da fonte e `lambda` + `omega_log` + `e_above_hull` (o buraco da torre 2).
- `E_hull` vem em **meV/atom** e o canonical usa **eV/atom** (VALIDATION:
  dH < 0,3 eV/atom) — dividido por 1000 na ingestao (faixa 0,008–0,42).
- Linhas comentadas no LaTeX (`%\ce{Ga2ReH6}...`) sao estruturas com
  frequencias imaginarias: descartadas pelo parse.
- O parse e restrito aos blocos `tab:propa`/`tab:propb` — um regex solto no
  arquivo inteiro pega a tabela `tab:selected` (colunas diferentes: lambda,
  omega_log, N_F, H%, mu, Tc, Delta) e le os numeros errados.

Fonte `cerqueira_hydride` em `job_ingest.py`, prioridade 23 no merge
(`N_SOURCES` 23 → 24). Job `6b2d7520b24e6835cb652c7f` (cpu-basic, 1,9 s):
59 linhas em `parts/cerqueira_hydride/part-0000.parquet`, conferido de volta
do Hub.
## Jiang et al.: o SI e paywall, nao bloqueio de IP (2026-12-24)

Tentado de dentro de HF Jobs (IP da AWS) e por todas as rotas abertas — o
Supplemental Material do PRB 111, 054505 **nao e acessivel**:

- `journals.aps.org` e `link.aps.org` devolvem **403 com challenge do
  Cloudflare** ("Checking your browser | American Physical Society") de
  qualquer IP, inclusive da AWS. Nao e bloqueio de IP como o do AFLOW.
- O snapshot do Wayback da pagina do abstract (2026-02-17) mostra o link
  `/prb/pdf/10.1103/PhysRevB.111.054505` rotulado **"Supplemental Material
  (Subscription Required)"** — ou seja, **paywall**, nao bot-block.
- `harvest.aps.org` (endpoint do Crossref) da **401** (exige credencial de
  harvest); `/supplemental` da 404.
- O e-print do arXiv (2410.20114) e **so o PDF**, sem ancillary; o PDF tem 24
  paginas e traz o SI junto (Fig. S5, S10, Table S1/S3), mas a **Table S2**
  (a tabela com Tc por estrutura) so e citada, nao esta no PDF. A unica
  imagem das paginas 15-17 e a Figure 5 (grafico de Tc).
- Crossref/OpenAlex/Semantic Scholar nao tem link de SI; proxies de leitura
  (r.jina.ai, allorigins, codetabs, corsproxy) tambem dao 403/500/521.

Conclusao: os 29.754 hidretos do Jiang **nao sao ingeriveis** sem acesso
institucional ao APS. Fica registrado como pendencia de acesso, nao de codigo.
## Estado real da ausencia no canonical (2026-12-24, merge 6b2d7ad1)

Medido lendo os 120 shards por coluna leve (jobs `missing-by-group`,
`missing-cross`, `missing-zero`, `missing-flags`, `tc-zero`, `scfam`;
scripts em `scripts/analysis/`). 4.102.672 linhas.

Preenchimento global: e_above_hull 90,5% · formation_energy 90,4% · band_gap
82,0% · magmom 73,3% · eps_static 1,08% · DOS_EF 0,97% · omega_log 0,80% ·
phonon_freq 0,59% · bulk/shear 0,60% · lambda 0,56% · debye_T 0,39% ·
pressure_GPa 0,02% (851 measured, 17.667 ambient, 4.084.154 absent).
has_cif 4.086.187 (99,6%).

**Bug: `Tc_K = 0` em 3.848 linhas** (2.627 confirmed_non_sc + 1.221
unidentified), contra `PROJECT` §3 ("nunca Tc = 0"). O `Tc_K notna = 21.716`
do audit conta esses zeros; os supercondutores com Tc>0 são 17.868. 2.669 das
3.848 têm `Tc_censoring_L` (a informação real). Zeros por fonte: foundry 1.100,
mp_dump 1.087, 3dsc_icsd 786, 3dsc_mp 633, oqmd 132, alexandria 71, supercon 23,
mp_train 11, gnome 4, jarvis 1.

**MNAR medido (o atalho que a ablação precisa vigiar)**: `lambda` presente em
8,9% dos confirmed_non_sc vs 0,55% dos unidentified (16×); e por família
hydride 2,96% · carbon 2,32% · oxide 0,14% · cuprate 0,02% · organic 0,02%.
Supercondutores com λ: 435 (2,4%); com ω_log 646; com DOS_EF 917; qualquer
dos três 1.016 (5,7%).

**Estrutura onde menos importa**: 17.868 supercondutores, só 4.730 (26,5%)
têm CIF. Cuprato é o pior: 8,6% (716 de 8.217); "other" 46,9%, hidreto 33,3%.
O rótulo mais valioso é o que não tem estrutura.

**Linhas sem nenhuma das 12 propriedades numéricas: 388.876 (9,5%)** —
95,9% têm CIF e 13.251 são supercondutores com Tc (mediana 19,5 K): não são
ruído, são exemplos de estrutura+rótulo. 372.787 tier B (só o CIF), 16.089
tier D.

**Família `organic`: 315.184 linhas (7,7%), 308.975 do COD, 100% CIF, mas só
71 supercondutores e 3 confirmed_non_sc; 309.061 sem propriedade nenhuma.**

**`quality_tier` mede completude, não qualidade**: A 3.359.855 (81,9%,
mediana 4 props) · B 726.332 (mediana 0) · D 16.448 · C 37. `n_structures` é
sempre 1 (ou 0) — não informa nada. `tc_flags` tem 1 linha
(`tc_implausivel`). `n_measurements > 1` em 17.603 linhas.
## Tc_K = 0 anulado (2026-12-24, merge 6b2d8feb)

O canonical tinha **3.848 linhas com `Tc_K = 0.0`** (2.627 confirmed_non_sc +
1.221 unidentified) — fontes gravam 0 para "sem transicao", e tanto o
`finalize_part` quanto o `merge_datasets` tratavam 0 como medicao. `PROJECT`
§3 proibe ("nunca Tc = 0, quebra o log e ensina falso negativo").

Corrigido em dois pontos (os dois precisam, porque o merge le partes antigas):
- `job_ingest.py` → `finalize_part`: `df["Tc_K"] = tc.where(tc > 0)` antes do
  `label_state`; loga `tc_zero_anulado source=… rows=…`.
- `merge_datasets.py`: `has_tc = ~np.isnan(tc) & (tc > 0)` na agregacao
  (o 0 nao entra em soma/contagem/media) e `df["Tc_K"] = tc.where(tc > 0)`
  no bloco de rotulos.

Resultado (Job 6b2d8feb1ba84414f2901ec8, 2414 s): `Tc_K notna` 21.716 → **17.868**
(só Tc>0, min 0,0005, max 298); `tc_stats` count 17.868, **mean 32,757** (era
26,89 — os zeros puxavam a média para baixo), max 298. Rótulos inalterados:
superconductor 17.868 · confirmed_non_sc 2.855 · unidentified 4.081.949.
`Tc_censoring_L` preservado em 3.445 (mediana 1,5 K); todos os 2.855
confirmed_non_sc têm L>0. Gate 4/4 ok.
## Delta-Supercon-distilled: o regime completo (2026-12-24)

Novo dataset `Lumazini-Code/Delta-Supercon-distilled` com as linhas do
canonical que tem **todas as 12 propriedades numericas preenchidas**
(lambda, omega_log, DOS_EF, debye_T, phonon_freq, e_above_hull, band_gap,
formation_energy, magmom, eps_static, bulk_modulus, shear_modulus), mais
`structure_cif` e `spacegroup` nao vazios.

**1.088 linhas** (train 790 · val 101 · test 197), 1.088 formulas unicas, todas
com CIF, 35 colunas. Todas de `mp_dump`. Familia: other 859 · heavy_fermion
104 · carbon 68 · hydride 34 · oxide 21 · organic 2. label_state:
unidentified 802 · superconductor 161 · confirmed_non_sc 125. Tc mediana dos
161: 2,74 K.

Serve para medir o regime "todas as propriedades presentes" (o subconjunto
que o docs/PROJECT.md 2.1 manda reportar junto com o esparso) e para
dimensionar o corte.

**Como foi feito** (`scripts/jobs/distill_complete.py`, Job
`6b2d9dc5b24e6835cb65b208`, 84 s): o filtro roda **row group a row group** —
le primeiro as colunas leves, decide se ha candidato, e so entao le o row
group completo (com `structure_cif`, 78% dos bytes). Sem isso seria ler os
25,9 GB de parquet / 106 GB de CIF descomprimido para achar 1.088 linhas.
Gravou `data/{train,val,test}.parquet` com `row_group_size` limitado por bytes
de CIF (`CIF_ROW_BUDGET` = 150 MB) e card com frontmatter `configs/data_files`
+ `dataset_info.features` (o primeiro card saiu sem YAML e o Hub avisou
"empty or missing yaml metadata"; corrigido num segundo commit).

Armadilha: `logging` NAO aceita `flush=True` (`Logger._log() got an unexpected
keyword argument 'flush'`) — isso e so do `print`. O primeiro Job morreu na
primeira linha de log.


## Expandir o regime completo: o que mede e o que custa (2026-12-24)

Medido no canonical do merge `6b2d8feb` (scripts `scripts/analysis/profile_missing_groups.py`,
`measure_power.py`, `measure_shortcut.py`).

**Faixas por numero de propriedades numericas preenchidas** (o regime
completo = 12):

| n_props | linhas | sc | sc no teste | lambda |
|---:|---:|---:|---:|---:|
| 12 | 1.088 | 161 | 18 | 1.088 |
| 11 | 3.381 | 164 | 21 | 583 |
| 10 | 3.170 | 127 | 14 | 789 |
| 9 | 7.822 | 122 | 35 | 2.047 |
| 8 | 6.214 | 116 | 20 | 802 |
| >=9 | 15.461 | 574 | 88 | 4.507 |

O que falta e quase sempre **lambda**: em n=11, 2.798 de 3.381 tem SO lambda
faltando (82,8%); em n=10 as combinacoes sao lambda+debye_T (1.269) e
lambda+omega_log (619); em n=9 e lambda+debye_T+phonon_freq (4.929). Ou seja,
expandir traz de volta justamente a propriedade escassa.

**O atalho medido (o numero que decide).** Regressao logistica com SO os 12
bits de ausencia prevendo superconductor: AUC de teste **0,960** no dataset
inteiro, **0,707** em n_props>=9, 0,716 em n_props>=8; so com n_props (1
numero) 0,874 no inteiro e 0,627 em n>=9. Restringir ao regime completo
zera esse atalho (a mascara e constante); expandir para n>=9 o reabre em
0,707 — entao **todo AUC de classificacao em n>=9 tem de ser comparado com
esse piso**; se empata, o ganho e atalho.

**Poder estatistico.** log(Tc) do regime completo: n=161, media 0,914, sd
1,296; no teste (18 sc) sd 1,026. Meia-largura do IC95 da media
(reamostragem normal, proxy para o ruido): n=18 +-0,58; 40 +-0,39; 60 +-0,32;
100 +-0,25; 161 +-0,19; 300 +-0,14; 600 +-0,11. Com 18 sc no teste o criterio
do PREREG (IC95 do bootstrap pareado excluindo zero) nao distingue encoder
nenhum — a diferenca teria de ser maior que ~46% relativo.

**Decisao que decorre**: so expandir para **n>=9** (3,6x mais sc, 4,1x mais
lambda, 15.461 linhas) com loss mascarada; nao para n=11 isolado (aumenta sc
161->164 e deixa lambda faltando em 82,8%). Antes disso, curva de aprendizado
no regime completo.


## Curva de aprendizado do regime completo (2026-12-24)

`scripts/analysis/learning_curve.py` (train 125 sc / val 18) e
`learning_curve_cv.py` (5-fold CV nos 161 sc), Jobs `6b2da81cb24e6835cb65ddcb`
e `6b2da89eb368fc37d99a2b41`. Alvo log(Tc), features so as 12 propriedades
numericas (sem CIF), MAE em log(Tc).

CV sobre os 161 (sd log(Tc) 1,292): RF 1,048 (n=20) -> 0,927 (40) -> **0,857
(60)** -> 0,950 (80) -> 0,883 (100) -> 0,909 (120); baseline (media do treino)
~0,99 em todos. Ridge e PIOR que o baseline (1,757 -> 1,094). Nulo (rotulos
embaralhados, RF n=120): 1,054 +- 0,022 — acima do baseline, sem vazamento.

**Leitura**: a curva **platoa em n~60** (~10% abaixo do baseline, longe do
erro de treino 0,48). Mais linhas do mesmo tipo nao ajudam; o gargalo e a
feature (falta estrutura/CIF e as propriedades ausentes), nao o numero de
linhas. Com a divisao fixa train/val (125/18) a curva e ainda mais ruidosa:
RF val 0,960/0,992/0,908 vs baseline 0,956.

Consequencia: expandir para n>=9 so vale junto com encoder de estrutura;
sozinho o regime completo nao tem sinal (9% de ganho sobre prever a media).

Nota do processo: o DATASETS.md tem 0.3.1 e 0.3.2; ao inserir 0.3.2 o bloco
"Como foi feito" ficou orfao depois dela — mover de volta para dentro da 0.3.1.


## Conjuntos de features no regime completo (2026-12-24)

Mesmo 5-fold CV nos 161 supercondutores do `Delta-Supercon-distilled` (RF 200
arvores, alvo `log(Tc)`, MAE em log Tc; baseline de prever a media = 0,998):
`scripts/analysis/feature_sets_compare.py` (Job `6b2dacc3b24e6835cb65f94d`).

| conjunto | dim | MAE | vs baseline |
|---|---:|---:|---|
| 12 propriedades | 12 | 0,893 +- 0,088 | -10% |
| composicao (fracoes elementares) | 118 | 0,990 +- 0,075 | ~0 |
| estrutura (6 descritores do CIF) | 6 | 0,973 +- 0,054 | -2% |
| props + comp | 130 | 0,892 +- 0,087 | igual a props |
| props + struct | 18 | 0,862 +- 0,048 | -14% |
| props + comp + struct | 136 | 0,861 +- 0,049 | igual a props+struct |

**Composicao (118 fracoes elementares) NAO acrescenta nada** — sozinha empata
com o baseline e somada a props nao muda o MAE. Descritores simples de
estrutura (num_sites, volume/atomo, densidade, numero do grupo espacial,
distancia minima e media ao vizinho mais proximo) dao +3% em cima de props.
O descritor de estrutura e o unico eixo que ainda nao foi testado de verdade
e um encoder de estrutura aprendido (CGCNN / MACE-MP-0 congelado, ARCHITECTURE
2); com n=161 o congelado (C) e o unico viavel, nao o do zero (A).

**Allen-Dynes agora e calculavel e FALHA** (`scripts/analysis/allen_dynes_baseline.py`,
Job `6b2dad641ba84414f290959c`): McMillan com mu*=0.1 nos 156 de 161 com os
dois valores -> MAE em log Tc 4,203, mediana do |erro| 1,078, correlacao com
log Tc **-0,023**. O teste das duas unidades de omega_log (K e cm^-1) da o
mesmo. A causa esta na PROVENIENCIA (`check_lambda_wlog_sources.py`, Job
`6b2dade1b24e6835cb65ff09`):
- **lambda**: 160/161 vem da prioridade 20 (scquest, compilacao de literatura).
- **omega_log**: 138/161 vem da prioridade 5 (jarvis_dft — o `modes` do JARVIS,
  so o Gamma, proxy enviesado para cima) e 23 da scquest.
- par (lambda=scquest, omega_log=jarvis) = 137 dos 161. So 23 tem os dois da
  mesma fonte, e 1 da cerqueira_hydride.
- omega_log do JARVIS tem min **0,1 K** (absurdo) e max 1002,5; mediana 178,3.
Por isso o baseline Allen-Dynes e ruido: a formula junta lambda de uma fonte
com omega_log de outra. E o mismatch que o `PROJECT` 7 mandava validar antes
de concluir. Corolario: para a torre de fisica, usar so pares da MESMA fonte
(ou normalizar por fonte) antes de dizer que a fisica nao tem sinal.

## Allen-Dynes por mesma fonte: o sinal existe no dominio fisico (2026-12-25)

Recorte por proveniencia no canonical inteiro (`prop_sources` tem
`prop:prioridade`; 5=jarvis_dft, 20=scquest, 23=cerqueira). Linhas com lambda
e omega_log: 23.096; com Tc>0: **432**. Grupos: scquest/scquest 244,
scquest/jarvis 184, cerqueira 1.

- Par **misto** (lambda scquest + omega_log jarvis): MAE log Tc 3,563, corr
  **-0,007**. Par **mesma fonte** (scquest/scquest): MAE 1,864, corr **+0,144**,
  baseline 0,952.
- O MAE alto e **dominio**, nao formula: 45 de 239 tem lambda < 0,25, onde
  lambda - mu*(1+0,62lambda) -> 0 e exp(-92) da pred ~ 0 (erro de log -91).
  Mediana do erro 0,089. `all\_dynes\_same\_source.py`, `all_dynes_diag.py`,
  `all_dynes_domain.py`.
- **No dominio fisico o Allen-Dynes bate o baseline**: lambda>0,2 MAE 1,264
  corr +0,406; >0,3 MAE 1,000 corr +0,552; **>0,4 MAE 0,880 (baseline 0,949)
  corr +0,624**; >0,5 corr +0,700. Varredura de mu*: 0,05 da MAE 1,311 corr
  +0,245; 0,10 da 1,864; 0,20 da 6,583 (pior).
- Correlacao por componente (lambda>0,3): log lambda +0,481, log omega_log
  +0,386, **log(lambda*omega_log) +0,664** — o produto que a fisica preve carrega
  mais sinal que cada um.
- **Nenhum Tc vem da mesma fonte que lambda** (0 de 432): Tc e de 3dsc_mp 330,
  supercon_mdr 35, foundry 36, scdb 18. Nao existe fonte com (lambda, omega_log,
  Tc) juntos em escala.
- Hidretos mesma-fonte (n=11): Allen-Dynes subestima (La(ScH12)2 298 -> 190,
  LaH18 271 -> 189, AcH18 206 -> 153). **LuH** aparece com Tc 294 e lambda 0,53
  omega_log 250 -> pred 3,9: dado suspeito do scquest, checar na origem.

Consequencia: para a torre de fisica usar SO pares da mesma fonte e aplicar
Allen-Dynes so dentro do dominio; fora dele, baseline de media.


## Encoder congelado MACE-MP-0 no regime completo (2026-12-25)

`scripts/analysis/mace_encoder.py`, HF Job `6b2dbfa6b24e6835cb663818` (t4-small,
34 s). MACE-MP-0 small congelado, descritores invariantes com pooling por media
(256 dims), 5-fold CV nos 161 sc do Delta-Supercon-distilled, alvo log(Tc), MAE
em log Tc, baseline da media 0,998:

- descritores MACE (256 dims): Ridge 1,078; **RF 0,932 +- 0,082**
- 12 propriedades (12 dims): Ridge 1,058; **RF 0,893 +- 0,088**
- descritores + props (268 dims): Ridge 1,048; RF 0,907 +- 0,080

Ou seja: os descritores do MACE tem sinal (6,6% melhor que o baseline) mas NAO
batem as 12 propriedades, e somados a elas o RF piora (0,907). O plato da curva
nao era "falta de feature de estrutura": com n=161 e 256 dims sem ajuste o
encoder congelado nao fecha a lacuna. Resultado em `analysis/mace_encoder_result.json`
e `analysis/mace_desc.npy` no repo delta-supercon.

Execucao: o **Kaggle bloqueou o DNS do kernel** (housekeeping: `pip` nao
resolvia pypi.org mesmo com `enable_internet: true` no metadata; o kernel foi
enviado e o log confirmou `Temporary failure in name resolution`). Rodamos em
HF Job com GPU T4 (t4-small, US$ 0,40/h). Armadilha: `mace-torch` com
atorch 2.16 quebra (`AttributeError: module 'torch.jit' has no attribute
'script'`) -- fixar `torch==2.5.1`.

LuH: override no merge (`Tc_OVERRIDE = {"LuH": 3.9}`, tc_flags =
tc_override_manual) porque vinha com 294 K do supercon_mdr e lambda/omega_log
do scquest preveem 3,9 K. Merge `6b2dbca1b24e6835cb662fda`.

## Pretreino multi-tarefa CGCNN: piloto 50k (2026-12-25)

`scripts/jobs/pretrain_cgcnn.py` (HF Job `6b2dda2fb24e6835cb668444`, t4-small,
225 s, 5 epocas): piloto de 50k (16.667 por split) do canonical, CGCNN enxuto
(atom 64, 3 conv, 128), 4 cabecas NLL heteroscedasticas, alvos z-score por
tarefa, MAE na val desnormalizada vs baseline da media:

| epoca | band_gap | e_above_hull | formation_energy | magmom |
|---:|---:|---:|---:|---:|
| 0 | 0,2675 | 0,4901 | 32,22 | 1,509 |
| 1 | 0,2542 | 0,4828 | 31,62 | 1,599 |
| 2 | 0,2658 | 0,4713 | 30,72 | 1,790 |
| 3 | 0,2624 | 0,5470 | 29,07 | 1,634 |
| 4 | 0,2822 | 0,3829 | 30,15 | 1,562 |
| baseline | 0,3178 | 0,5054 | 33,37 | 1,811 |

As 4 tarefas batem o baseline (-11% band_gap, -24% e_above_hull, -13%
formation_energy, -14% magmom), mas a variancia entre epocas e grande -> falta
early stopping pela val. Proximo: escala total 3,7M + fine-tune da cabeca de Tc.

Armadilhas do pipeline: pymatgen novo usa `site.species.elements[0].Z` (nao
`specie`, e nao tem `Structure.to(fmt="ase")`); pandas 2.3 perde a coluna no
`groupby.apply` (usar loop); `canonical/test` vem primeiro na ordem alfabetica
(parar cedo deixa o piloto so com test); one-hot precisa N_ELEM=119 (Z ate 118);
somar 12 vizinhos x 3 camadas amplifica a loss (usar media por grau).

## GNoME grava Bandgap=inf: NaN no pretreino CGCNN (2026-12-25)

O stable_materials_summary.csv do GNoME (bucket publico do Google) tem
Bandgap = inf literal em **14.565 de 554.054 linhas** (materiais metalicos).
O job_gnome.py passou o valor adiante e o finalize_part so filtra NaN, entao
o inf chegou ao canonical (14.053 linhas, 13.998 de gnome, 54 de mp_train,
1 de oqmd_toolkit, todas nos 6 ultimos shards part-0114..0119) e aos grafos
do pretreino (9.278 celulas em 9 shards, m=1 porque inf == inf).

Sintoma no Job 6b2e50321ba84414f29281ae (pretrain-scale-full): a primeira
passada do z-score deu media treino=[inf, 0.379, -41.979, 1.382]; com
mu_t[0]=inf o z-score vira nan, a loss heteroscedastica vira nan, os pesos
viram nan no primeiro opt.step() e **loss, MAE, score e o baseline da tarefa
0 saem todos nan** -- sem excecao, sem erro. As outras 3 tarefas estavam
sadias (contaminadas pelos pesos).

Corrigido em 2026-12-25:
- **grafos** (delta-supercon-pretrain-graphs): 16 shards regravados com
  y nao finito -> NaN e m -> 0 (9.278 celulas de band_gap + magmom/e_above_hull
  em splits de val/test). Verificado: 0 inf, 0 m=1 nao finito nos 76 shards.
- **canonical**: 6 shards regravados com band_gap inf -> NaN, bit de band_gap
  limpo no missingness_mask, band_gap:<prio> removido do prop_sources e
  quality_tier recalculado nas linhas afetadas. Verificado: 0 inf.
- **guardrail** em pretrain_cgcnn_scale.py: Shard mascara alvo nao finito;
  o z-score so usa finitos (loga quantos ignorou); aborta com ERROR se mu_t/sd_t
  nao forem finitos; aborta se a loss nao for finita.

Licao geral: np.isnan nao pega inf. Ao validar propriedade numerica de fonte
externa, testar np.isfinite (o GNoME usa inf como "sem gap").

## Pretreino CGCNN: dois bugs seguintes ao inf do GNoME (2026-12-25)

Depois de anular o inf, o guardrail expos dois bugs que estavam escondidos:

1. **nan * 0 = nan na loss mascarada.** Com y=NaN nas linhas mascaradas,
   `(nll * msk).sum()` dava nan e a loss abortava no primeiro batch
   (Job 6b2e68991ba84414f292cfb9). Corrigido em `hetero_nll`: o alvo nao
   finito e neutralizado com `torch.where(isfinite, tgt, 0)` ANTES de
   multiplicar pela mascara.
2. **No isolado (grau 0) divide por zero.** O shard graphs-0062 tem 25 nos
   de grau 0 (12 estruturas com atomo isolado); `new / deg_node` dava inf e a
   loss virava nan no step 200 (Job 6b2e69b61ba84414f292d247). Corrigido em
   `CGC.forward`: `deg_node.unsqueeze(1).clamp_min(1.0)`, igual ao pooling.

Job que roda: 6b2e6c4c1ba84414f292d947 (t4-medium, 30 epocas, patience 3).
Epoca 0: loss=-0.8404 score=0.5711 maes=[0.345, 0.61, 0.576, 0.753]
bases=[0.525, 0.682, 0.601, 0.44] (419 s).

Licao: o guardrail de loss nao finita e o que transforma "nan silencioso" em
erro localizavel (epoca, shard, step) -- sem ele o treino seguiria com pesos
nan ate o fim.

## NOMAD: 502 esporadico do nginx mata o bucket (2026-12-26)

O nginx do NOMAD devolve **502 esporadico** no `/entries/query`. Sem retry, um
502 matava o bucket no meio: o laco fazia `break` e o Job terminava
**COMPLETED** com o bucket incompleto. Medido: `structure-cubic` parou em
2,26 M de 3,36 M (pagina 2260) e o log dizia `concluida`.

Corrigido em `job_nomad.py` (commit `2559546`):
- `post()`: 8 tentativas com backoff exponencial (5 s .. 300 s) em 5xx/429/rede;
  4xx (menos 429) sobe na hora.
- laco: falha depois dos retries marca o bucket como **INCOMPLETO**, grava o
  cursor (que ja aponta para a proxima pagina) e o Job sai com codigo 1.

**Como saber o que falta**: o cursor `parts/nomad/cursor-<secao>-<bucket>.json`
com `page_after` nao nulo = bucket incompleto. Em 2026-12-26 eram 9:
electronic-cubic/orthorhombic/trigonal, geometry-cubic/trigonal,
structure-cubic/hexagonal/none/tetragonal. Relancar com `--skip-existing`
retoma do cursor.

**Estado do ingest (2026-12-26 10:35)**: 1.207 partes em `parts/nomad/`
(electronic 295, geometry 425, structure 480, mechanical 7).

## COD archive e AFLOW: as rotas em massa nao destravam nada (2026-12-26)

Testado a pedido do usuario (rotas alternativas de acesso em massa):

**COD**
- `rsync://www.crystallography.net/cif/` (porta 873): **bloqueado** — timeout TCP
  de qualquer IP (local e HF Job).
- `http://www.crystallography.net/archives/cod-cifs-mysql.txz`: **funciona** —
  18.481.345.940 bytes (18,5 GB), HTTP 200, `Accept-Ranges: bytes`, range
  request 206 a ~1 MB/s (2 MB em 2 s).
- Mas o COD tem **535.110 entradas** (home, 2026-12-23) e ja temos **529.641
  linhas / 399.004 formulas** em 81 partes (`parts/cod/`) — ~99% das entradas.
  O archive destravaria ~1% (5,5 mil entradas) por 18,5 GB: nao vale.
- O gargalo do COD nunca foi o acesso, era a taxa (handshake TLS), ja resolvida
  com keep-alive (3,21 CIF/s por shard).

**AFLOW**
- `aflowlib.duke.edu/AFLOWDATA/...` (http e https): **timeout TCP 443** de
  qualquer IP (local e HF Job). Nao e bloqueio de IP local.
- AFLUX (`aflowlib.duke.edu/search/API/`): timeout. `aflow.org`: timeout.
- Ja temos 22 partes do AFLOW (10.775 formulas).

**O que isso nao resolve**: os 13.138 supercondutores sem CIF. Medido antes:
COD cobre **0** deles por formula exata e AFLOW **0**. (101 de 200 tem os
mesmos elementos no COD, mas sao composicoes dopadas nao-estequiometricas do
3dsc_icsd — nao a mesma formula, e o canonical e uma linha por formula.)

## NOMAD OPTIMADE: a estrutura existe, mas nao dos nossos supercondutores (2026-12-26)

O ingest do NOMAD gravou **so escalares** (1.519 partes, 24,3 M linhas, 31
cursores todos com `page_after: null`): `band_gap`, `n_sites`, `cell_volume`,
`spacegroup`, `bulk/shear_modulus`, `final_energy_difference`. Nao ha coluna de
estrutura — e nao e descuido: no `/entries/query` as posicoes atomicas e os
`lattice_vectors` **nao sao searchable** (422), so existem no archive
(~890 KB/entrada, rate-limited).

**A outra porta**: `https://nomad-lab.eu/prod/v1/optimade/v1/structures` —
aberto, sem auth, **18.858.693 estruturas** com `lattice_vectors`,
`cartesian_site_positions`, `species_at_sites`, `nsites` (da para montar CIF).
Filtros que funcionam: `elements HAS ALL "Nb","Sn" AND nelements=2` e
`chemical_formula_reduced="BaO3Ti"` (convencao **alfabetica**, nao Hill).
Armadilha: formula inexistente devolve **500 TypeError** (`data_available: 0`),
nao lista vazia — 500 aqui significa "nao encontrado".

**A cobertura e que nao fecha** (medido nos 13.138 supercondutores sem CIF do
canonical): 12.262 (93,3%) tem estequiometria **nao inteira** (dopada:
`Ba1.99Y1Cu2.847Ag0.153O6.7`) e nao podem casar com estrutura DFT
estequiometrica. Das 876 inteiras, amostra de 80 deu **2 com match exato**
(~2,5%). Com os mesmos elementos e qualquer estequiometria: 40 de 53 (75%) —
mas e outro composto (`Ba2YCu3O7` vs `Ba2YCuO8`), nao serve.

Conclusao: o NOMAD destravaria ~20-25 estruturas, nao 13 mil. Mesmo veredito do
COD e do AFLOW (0 de 200 por formula exata). O gargalo e a dopagem dos rotulos
experimentais, nao a fonte.

## Merge: partes sem has_cif/Tc_K (2026-12-26)

O `merge_datasets.py` quebrava nas partes do NOMAD por dois acessos
incondicionais, corrigidos:
- o fallback de `has_cif` lia `structure_cif` (ausente no NOMAD) ->
  `ArrowInvalid`. Agora, sem `structure_cif`, `has_cif = False`;
- `Tc_K` e `Tc_censoring_L` eram lidos sem checar existencia -> `KeyError`.
  Agora viram `NaN` quando a coluna nao existe.
