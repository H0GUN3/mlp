"""Read only the two required entries from the authors' public TAB archive."""

import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = "https://drive.usercontent.google.com/download?id=1V5BAHWBKU8uih3hE1R7WdF6_crZlIbQT&export=download&confirm=t"


class RangeReader(io.RawIOBase):
    def __init__(self, url=URL):
        self.url = url
        self.position = 0
        self.transferred = 0
        self.requests = []
        self.size = None
        self._range(0, 0)

    def _range(self, start, end):
        length = end - start + 1
        if length > 4 * 1024**2 or self.transferred + length > 8 * 1024**2:
            raise ValueError("Bounded partial-download budget exceeded.")
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end):
                raise ValueError("Server did not honor the exact bounded range.")
            total = int(match.group(3))
            if self.size is not None and total != self.size:
                raise ValueError("Archive changed during retrieval.")
            self.size = total
            body = response.read(length + 1)
        if len(body) != length:
            raise ValueError("Unexpected range length.")
        self.transferred += len(body)
        self.requests.append({"start": start, "end": end, "bytes": len(body)})
        return body

    def seek(self, offset, whence=0):
        if self.size is None:
            raise ValueError("Unknown archive size.")
        target = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if whence not in (0, 1, 2) or target < 0:
            raise ValueError("Invalid seek.")
        self.position = target
        return target

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def read(self, size=-1):
        if self.size is None:
            raise ValueError("Unknown archive size.")
        available = max(0, self.size - self.position)
        size = available if size < 0 else min(size, available)
        if not size:
            return b""
        result = self._range(self.position, self.position + size - 1)
        self.position += len(result)
        return result


def main():
    destination = ROOT / "data"
    if destination.exists():
        raise FileExistsError("Do not overwrite a retrieved source.")
    reader = RangeReader()
    with zipfile.ZipFile(reader) as archive:
        names = [name for name in archive.namelist() if "__MACOSX" not in name]
        candidates = [name for name in names if name.endswith("/CalIt2.csv")]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous CalIt2 source: {candidates}")
        dataset_name = candidates[0]
        metadata_name = str(Path(dataset_name).parent / "DETECT_META.csv")
        if metadata_name not in names:
            candidates = [name for name in names if name.endswith("/DETECT_META.csv")]
            if len(candidates) != 1:
                raise ValueError(f"Ambiguous split metadata: {candidates}")
            metadata_name = candidates[0]
        entries = {}
        for name in (dataset_name, metadata_name):
            info = archive.getinfo(name)
            if info.file_size > 5 * 1024**2 or info.compress_size > 4 * 1024**2:
                raise ValueError("Selected file exceeds the bounded unit size.")
            content = archive.read(name)
            entries[name] = (info, content)
    destination.mkdir()
    receipt = {"source_url": URL, "archive_bytes": reader.size,
               "transferred_bytes": reader.transferred, "requests": reader.requests, "entries": {}}
    for name, (info, content) in entries.items():
        output = destination / Path(name).name
        with output.open("xb") as stream:
            stream.write(content)
        receipt["entries"][name] = {
            "output": output.name, "bytes": len(content),
            "compressed_bytes": info.compress_size, "zip_crc32": info.CRC,
        }
    with (ROOT / "DOWNLOAD.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("DATA_RETRIEVED", receipt["transferred_bytes"], "of", receipt["archive_bytes"], "bytes")
    print("ENTRIES", receipt["entries"])


if __name__ == "__main__":
    main()
