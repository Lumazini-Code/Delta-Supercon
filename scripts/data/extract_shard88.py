"""Extrai as linhas recuperaveis do membro truncado do MP dump (idx 88).

O JSON e colunar: {task_id: {...}, formula_pretty: {...}, calcs_reversed: {...}}.
A descompressao parou a 2.203.792.602 de 2.208.486.804 bytes, entao o arquivo
termina no meio de um valor de calcs_reversed.

Memoria constante: cada entrada de calcs_reversed e convertida em linha e
descartada na hora. Acumular as 10.000 entradas num dict custa ~2 GB de RAM e
foi o que travou a maquina; aqui o pico fica no tamanho de UMA entrada.
"""
import logging, sys, time
from pathlib import Path

import ijson
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import job_mp_dump as m

JSON = Path("/var/tmp/shard88/member.json")
OUT = Path("/var/tmp/shard88")
CHUNK = 2000

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
log = logging.getLogger("extract88")


def read_small_column(name):
    """Le uma coluna de valores escalares (task_id, formula_pretty)."""
    out = {}
    t0 = time.monotonic()
    try:
        with open(JSON, "rb") as f:
            for key, value in ijson.kvitems(f, name):
                out[key] = value
    except Exception as ex:
        log.warning("%s truncou em %d: %s", name, len(out), type(ex).__name__)
    log.info("%s: %d entradas em %.0fs", name, len(out), time.monotonic() - t0)
    return out


def row_from_calc(key, cr, red, tid):
    """Converte uma entrada de calcs_reversed em linha canonica."""
    if not cr:
        return None
    out = (cr[0] or {}).get("output") or {}
    cif = ""
    sg = ""
    try:
        from pymatgen.core import Structure
        st = Structure.from_dict(out["structure"])
        cif = st.to(fmt="cif")
        sg = str(st.get_space_group_info()[1])
    except Exception:
        cif = ""
    eps = out.get("epsilon_static") or []
    return {
        "formula_reduced": red,
        "spacegroup": sg,
        "structure_cif": cif,
        "band_gap": out.get("bandgap"),
        "formation_energy": out.get("energy_per_atom"),
        "eps_static": eps[0] if isinstance(eps, list) and eps else np.nan,
        "magmom": (out.get("outcar") or {}).get("total_magnetization"),
        "efermi": out.get("efermi"),
        "source_id": tid,
    }


def main():
    t0 = time.monotonic()
    ids = read_small_column("task_id")
    formulas = read_small_column("formula_pretty")

    # formula reduzida calculada uma vez por chave; so o texto, nao a estrutura
    reds = {}
    for k, f in formulas.items():
        r = m.reduce_formula(f)
        if r:
            reds[k] = r
    log.info("formulas reduziveis: %d de %d", len(reds), len(formulas))

    rows = []
    written = 0
    skipped = 0
    parts = []
    try:
        with open(JSON, "rb") as f:
            for key, cr in ijson.kvitems(f, "calcs_reversed"):
                red = reds.get(key)
                if not red:
                    skipped += 1
                    continue
                row = row_from_calc(key, cr, red, ids.get(key))
                if row is None:
                    skipped += 1
                    continue
                rows.append(row)
                if len(rows) >= CHUNK:
                    df = pd.DataFrame(rows)
                    for c in m.NUMERIC_PROPS | {"efermi"}:
                        if c in df.columns:
                            df[c] = pd.to_numeric(df[c], errors="coerce")
                    df = m.finalize(df, "mp_dump", "v2022.10.28", "figshare-43350447")
                    p = OUT / ("recovered-part-" + format(len(parts), "04d") + ".parquet")
                    df.to_parquet(p, index=False, compression="zstd")
                    parts.append(p)
                    written += len(df)
                    log.info("parte %s linhas=%d total=%d em %.0fs", p.name, len(df),
                             written, time.monotonic() - t0)
                    rows = []
    except Exception as ex:
        log.warning("calcs_reversed truncou: %s %s", type(ex).__name__, str(ex)[:100])

    if rows:
        df = pd.DataFrame(rows)
        for c in m.NUMERIC_PROPS | {"efermi"}:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = m.finalize(df, "mp_dump", "v2022.10.28", "figshare-43350447")
        p = OUT / ("recovered-part-" + format(len(parts), "04d") + ".parquet")
        df.to_parquet(p, index=False, compression="zstd")
        parts.append(p)
        written += len(df)

    log.info("concluido linhas=%d partes=%d puladas=%d em %.0fs",
             written, len(parts), skipped, time.monotonic() - t0)
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())