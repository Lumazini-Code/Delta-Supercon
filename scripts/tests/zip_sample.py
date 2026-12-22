#!/usr/bin/env python3
"""Mostra o schema de uma entrada do dump all_mp_tasks (zip remoto por range)."""
import gzip
import io
import json
import sys
import urllib.request
import zipfile

URL = sys.argv[1]
UA = {"User-Agent": "delta-supercon/0.1"}


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(
            self.url, headers={**UA, "Range": "bytes=%d-%d" % (self.pos, end)})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def describe(name, v, depth=0):
    pad = "  " * depth
    if isinstance(v, dict):
        print("%s%-26s dict n=%d keys=%s" % (pad, name, len(v), list(v.keys())[:8]))
    elif isinstance(v, list):
        print("%s%-26s list n=%d" % (pad, name, len(v)))
    else:
        print("%s%-26s %s" % (pad, name, repr(v)[:80]))


def main():
    f = io.BufferedReader(HttpFile(URL), buffer_size=1 << 20)
    with zipfile.ZipFile(f) as z:
        cands = [i for i in z.infolist()
                 if i.filename.endswith(".json.gz") and not i.filename.startswith("__MACOSX")]
        cands.sort(key=lambda x: x.compress_size)
        target = cands[0]
        print("entrada:", target.filename, "comp:", target.compress_size)
        raw = z.read(target)
    obj = json.loads(gzip.decompress(raw))
    print("raiz:", type(obj).__name__, "n=", len(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            describe(k, v)
        # formato colunar: cada chave raiz e um dict indexado por "0".."N-1"
        i = "0"
        print("\n-- tarefa", i, "--")
        for k in obj:
            describe(k, obj[k][i], 1)
        cr = obj["calcs_reversed"][i]
        if isinstance(cr, list) and cr:
            print("\ncalcs_reversed[0]:")
            for k, v in cr[0].items():
                describe(k, v, 1)
            out = cr[0].get("output")
            if isinstance(out, dict):
                print("\ncalcs_reversed[0].output:")
                for k, v in out.items():
                    describe(k, v, 1)
            d = cr[0].get("dos")
            if isinstance(d, dict):
                print("\ncalcs_reversed[0].dos:")
                for k, v in d.items():
                    describe(k, v, 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
