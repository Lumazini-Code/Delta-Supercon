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
- Cada documento (`DATASETS.md`, `PROJECT.md`, `docs/*.md`, `data/raw/RAW.md`,
  `data/samples/SAMPLES.md`) termina com uma seção `## Fontes` com os links.
- Ao atualizar um documento, conferir se a fonte nova entrou na seção.

## Convenções de código

- Comentários e docstrings explicam o motivo técnico e o comportamento, nunca o
  processo que gerou a mudança (sem "plano 3", "o usuário pediu").
- Recursos controlados por variável de ambiente são ativos por padrão (opt-out).
- Registrar descobertas de arquitetura e protocolo neste arquivo conforme forem
  encontradas, para o próximo agente não redescobrir.

## Documentos do projeto

- `PROJECT.md` — plano do modelo (two-tower, torre de física sem composição).
- `DATASETS.md` — levantamento das fontes e regras de curadoria.
- `docs/PIPELINE.md` — o que `scripts/build_dataset.py` faz, as armadilhas já
  encontradas e os métodos discutidos que ainda não foram escritos.
- `docs/ARCHITECTURE.md` — estudo de arquitetura do modelo: o que os dados
  permitem hoje, auto-supervisionado vs pré-treino supervisionado, arquiteturas
  candidatas, parâmetros, alvos da loss e decisões em aberto.
- `data/processed/` é derivado e ignorado pelo Git; versiona-se só a evidência
  (`audit.json`, card `README.md` e `sample.jsonl`).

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
