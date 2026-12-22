# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Mede taxa de download de CIF do AFLOW e o IP de saida do Job.

Duas perguntas:
  1. O gargalo e CPU ou rede? Se o tempo por entrada nao cair ao trocar
     cpu-basic (2 vCPU) por cpu-upgrade (8 vCPU), o limite e a rede.
  2. Jobs paralelos tem IP de saida distinto? Se sim, o limite por IP do
     servidor do AFLOW pode ser contornado com varios Jobs.
"""
import json, logging, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
log = logging.getLogger("bench")

UA = {"User-Agent": "delta-supercon/0.1 (aflow bench)"}
FIELDS = ("compound,auid,spacegroup_relax,Egap,"
          "energy_cell,energy_atom,density,volume_cell,geometry,species")
AFLUX = "https://aflow.org/API/aflux/"


def cgroup_cpus():
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return round(int(quota) / int(period), 2)
    except Exception:
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return round(q / p, 2)
    except Exception:
        pass
    return None


def public_ip():
    for u in ("https://api.ipify.org", "https://ifconfig.me/ip"):
        try:
            req = urllib.request.Request(u, headers=UA)
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read().decode().strip()
        except Exception:
            continue
    return "desconhecido"


def get(url, timeout=180, retries=5):
    last = None
    for i in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            log.warning("fetch falhou tentativa=%d err=%s", i, str(e)[:100])
            time.sleep(5 * i)
    raise RuntimeError("fetch esgotou: " + str(last)[:150])


def cif_urls(aurl):
    if not aurl or ":" not in aurl:
        return []
    host, path = aurl.split(":", 1)
    parts = path.strip("/").split("/")
    name = parts[-1]
    parent = parts[-2] if len(parts) > 1 else ""
    base = "https://aflowlib.duke.edu/" + path.strip("/")
    return [base + "/" + parent + "." + name + ".cif", base + "/" + name + ".cif"]


def fetch_cif(aurl):
    for u in cif_urls(aurl):
        try:
            req = urllib.request.Request(u, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception:
            continue
    return b""


def main():
    log.info("ip=%s os.cpu_count()=%d cgroup_cpus=%s",
             public_ip(), os.cpu_count(), cgroup_cpus())
    url = AFLUX + "?nspecies(4),$paging(0,1)," + FIELDS
    entries = json.loads(get(url))
    log.info("entradas disponiveis=%d", len(entries))
    sample = entries[2000:2600]
    for w in (8, 16, 24, 32):
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=w) as ex:
            res = list(ex.map(fetch_cif, [e.get("aurl") for e in sample]))
        dt = time.monotonic() - t0
        ok = sum(1 for r in res if r)
        log.info("workers=%2d: %.1fs ok=%d/%d -> %.4f s/entrada",
                 w, dt, ok, len(sample), dt / len(sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())