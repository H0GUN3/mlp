"""Fetch selected multivariate units from the authors' public TAB archive by HTTP range reads.

Only the named CSV entries and DETECT_META.csv are read; the 2 GB archive is not stored.
Existing outputs are never overwritten.
"""

import hashlib
import io
import json
from pathlib import Path
import re
import sys
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"
URL = "https://drive.usercontent.google.com/download?id=1V5BAHWBKU8uih3hE1R7WdF6_crZlIbQT&export=download&confirm=t"
CHUNK = 8 * 1024**2
BUDGET = 1024**3


class RangeReader(io.RawIOBase):
    def __init__(self):
        self.position, self.transferred, self.size = 0, 0, 0
        self._range(0, 0)

    def _range(self, start, end):
        if self.transferred + end - start + 1 > BUDGET:
            raise ValueError("Download budget exceeded.")
        request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise ValueError("Server did not honor the range request.")
            total = int(match.group(3))
            if self.size and total != self.size:
                raise ValueError("Archive changed during retrieval.")
            self.size = total
            body = response.read()
        if len(body) != end - start + 1:
            raise ValueError("Unexpected range length.")
        self.transferred += len(body)
        return body

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        size = available if size < 0 else min(size, available)
        parts = []
        while size > 0:
            step = min(size, CHUNK)
            parts.append(self._range(self.position, self.position + step - 1))
            self.position += step
            size -= step
        return b"".join(parts)


def main(names):
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    reader = RangeReader()
    with zipfile.ZipFile(reader) as archive:
        entries = [n for n in archive.namelist() if "__MACOSX" not in n and n.startswith("dataset/anomaly_detect/")]
        for name in ["DETECT_META.csv", *names]:
            target = OUT / name
            if target.exists():
                print("SKIP_EXISTS", name, flush=True)
                continue
            matches = [n for n in entries if n.endswith("/" + name)]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or missing entry {name}: {matches}")
            info = archive.getinfo(matches[0])
            body = archive.read(matches[0])
            if (zlib.crc32(body) & 0xFFFFFFFF) != info.CRC:
                raise ValueError(f"CRC mismatch for {name}")
            target.write_bytes(body)
            manifest[name] = {"entry": matches[0], "bytes": len(body), "zip_crc32": info.CRC,
                              "sha256": hashlib.sha256(body).hexdigest()}
            print("FETCHED", name, len(body), flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("FETCH_DONE transferred_bytes", reader.transferred, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
