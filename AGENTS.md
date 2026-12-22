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
