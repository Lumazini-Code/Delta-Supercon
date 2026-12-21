"""Detecta o numero real de vCPU disponiveis dentro de um container.

os.cpu_count() devolve os cores do HOST, nao a cota do container: num Job
cpu-upgrade (8 vCPU) ele reporta 64, e dimensionar o pool por ele cria 63
workers disputando 8 cores (thrashing, mais lento que serial).

A cota real esta no cgroup:
  v2: /sys/fs/cgroup/cpu.max          -> "<quota> <period>" ou "max <period>"
  v1: /sys/fs/cgroup/cpu/cpu.cfs_quota_us e cpu.cfs_period_us
Se nenhum existir, cai para os.cpu_count().
"""

from __future__ import annotations

import os
from pathlib import Path


def _cgroup_v2_quota():
    p = Path("/sys/fs/cgroup/cpu.max")
    if not p.exists():
        return None
    try:
        quota, period = p.read_text().split()
        if quota == "max":
            return None
        return int(quota) / int(period)
    except Exception:
        return None


def _cgroup_v1_quota():
    q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    pr = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if not (q.exists() and pr.exists()):
        return None
    try:
        quota = int(q.read_text().strip())
        period = int(pr.read_text().strip())
        if quota <= 0 or period <= 0:
            return None
        return quota / period
    except Exception:
        return None


def available_cpus():
    """vCPU efetivamente disponiveis (cota do cgroup, senao os.cpu_count())."""
    for fn in (_cgroup_v2_quota, _cgroup_v1_quota):
        q = fn()
        if q:
            return max(1, int(q))
    return max(1, os.cpu_count() or 1)


def worker_count(requested=0, reserve=1):
    """Workers para o pool: cota real menos os cores reservados ao processo pai.

    O pai faz o trabalho serial (download, gzip, json.loads, pandas, upload),
    entao reservar 1 core evita que ele fique esperando escalonamento.
    """
    total = available_cpus()
    if requested and requested > 0:
        return max(1, min(requested, total))
    return max(1, total - reserve)
