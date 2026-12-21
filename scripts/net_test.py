# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Testa conectividade de dentro do Job para os hosts do AFLOW."""
import socket, time, urllib.request

UA = {"User-Agent": "delta-supercon/0.1"}
HOSTS = [
    ("aflow.org", "https://aflow.org/API/aflux/?nspecies(4),$paging(1),compound"),
    ("aflowlib.duke.edu", "https://aflowlib.duke.edu/AFLOWDATA/LIB2_RAW/CZn/60/CZn.60.cif"),
    ("aflowlib.org", "https://aflowlib.org/API/aflux/?nspecies(4),$paging(1),compound"),
    ("huggingface.co", "https://huggingface.co/api/datasets/Lumazini-Code/delta-supercon"),
    ("ipify", "https://api.ipify.org"),
]

for name, url in HOSTS:
    try:
        ip = socket.gethostbyname(name)
    except Exception as e:
        ip = "dns falhou: " + str(e)[:40]
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            body = r.read()
        print("%-20s ip=%-16s OK %d bytes %.1fs" % (name, ip, len(body), time.monotonic()-t0))
    except Exception as e:
        print("%-20s ip=%-16s FALHOU %.1fs %s" % (name, ip, time.monotonic()-t0, str(e)[:60]))