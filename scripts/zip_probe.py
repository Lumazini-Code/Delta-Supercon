#!/usr/bin/env python3
"""Lista o conteudo de um zip remoto por HTTP range, sem baixar o arquivo.

Usa zipfile sobre um file-like que faz range requests: o zipfile le so o
diretorio central e os cabecalhos locais, entao um dump de 14 GB pode ser
inspecionado em segundos.
"""
import io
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
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(
            self.url, headers={**UA, "Range": "bytes=%d-%d" % (self.pos, end)})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    f = io.BufferedReader(HttpFile(URL), buffer_size=1 << 20)
    with zipfile.ZipFile(f) as z:
        infos = z.infolist()
        print("tamanho total:", f.raw.size)
        print("entradas:", len(infos))
        total_c = sum(i.compress_size for i in infos)
        total_u = sum(i.file_size for i in infos)
        print("comprimido total: %d (%.1f GB)" % (total_c, total_c / 1e9))
        print("descomprimido total: %d (%.1f GB)" % (total_u, total_u / 1e9))
        print("maiores entradas:")
        for i in sorted(infos, key=lambda x: -x.compress_size)[:12]:
            print("  %-58s comp=%11d raw=%11d" % (i.filename[:58], i.compress_size, i.file_size))
        print("menores entradas:")
        for i in sorted(infos, key=lambda x: x.compress_size)[:5]:
            print("  %-58s comp=%11d raw=%11d" % (i.filename[:58], i.compress_size, i.file_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
