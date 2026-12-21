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

## Convenções de código

- Comentários e docstrings explicam o motivo técnico e o comportamento, nunca o
  processo que gerou a mudança (sem "plano 3", "o usuário pediu").
- Recursos controlados por variável de ambiente são ativos por padrão (opt-out).
- Registrar descobertas de arquitetura e protocolo neste arquivo conforme forem
  encontradas, para o próximo agente não redescobrir.
