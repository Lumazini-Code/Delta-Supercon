"""Upload em lote para o Hub, respeitando o limite de commits por hora.

O Hub limita a 256 commits por hora por repositorio. Um commit por parte
estoura o limite em qualquer fonte grande: o Alexandria sozinho gerou 225
partes e o MP dump chegaria a 140. create_commit aceita varias operacoes de
uma vez, entao o custo vira 1 commit por lote.

Este modulo e copiado para dentro dos scripts de Job (que rodam em container
isolado e nao enxergam o repositorio), por isso nao importa nada do projeto.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger("batch_upload")


class BatchUploader:
    def __init__(self, repo, prefix, batch_size=25, workdir="/tmp/parts"):
        self.repo = repo
        self.prefix = prefix
        self.batch_size = batch_size
        self.pending = []
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.commits = 0
        self.files = 0

    def add(self, df, name):
        p = self.dir / name
        df.to_parquet(p, index=False, compression="zstd")
        self.pending.append((p, self.prefix + "/" + name, len(df)))
        log.info("parte pronta %s linhas=%d bytes=%d (lote %d/%d)",
                 name, len(df), p.stat().st_size, len(self.pending), self.batch_size)
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        from huggingface_hub import CommitOperationAdd, HfApi

        ops = [CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(p))
               for p, repo_path, _ in self.pending]
        api = HfApi()
        for attempt in range(1, 6):
            try:
                api.create_commit(repo_id=self.repo, repo_type="dataset",
                                  operations=ops,
                                  commit_message="ingest " + self.prefix + ": "
                                                 + str(len(ops)) + " partes")
                break
            except Exception as e:
                msg = str(e)
                if "rate limit" in msg.lower():
                    log.warning("rate limit de commits; esperando 15 min")
                    time.sleep(900)
                    continue
                log.warning("commit falhou tentativa=%d err=%s", attempt, msg[:150])
                if attempt == 5:
                    raise
                time.sleep(10 * attempt)
        for p, repo_path, n in self.pending:
            log.info("enviado %s linhas=%d", repo_path, n)
            p.unlink(missing_ok=True)
        self.files += len(self.pending)
        self.commits += 1
        self.pending = []
