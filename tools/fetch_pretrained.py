# SPDX-License-Identifier: MIT OR Apache-2.0
"""Downloads what tests/python/test_pretrained.py needs into data/, which git ignores.

    python tools/fetch_pretrained.py

ResNet-18 is torchvision's own checkpoint (BSD-3-Clause), MobileNetV2 is timm's (Apache-2.0). The
photos are the first 100 of COCO val2017; each keeps its photographer's licence. Never commit them.
"""
import hashlib
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
HUB = "https://huggingface.co/timm/{}/resolve/main/model.safetensors"
WEIGHTS = {
    "resnet18": (HUB.format("resnet18.tv_in1k"), "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81"),
    "mobilenet_v2": (HUB.format("mobilenetv2_100.ra_in1k"), "55ea4fb3a96010b933710ebf44fc965b070d5cd054d3f35e44f2d1320b4a714e"),
}
COCO = "http://images.cocodataset.org"


def get(url, first=None):
    head = {"Range": f"bytes={first}-"} if first is not None else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120) as r:
        return r.read()


class _Tail(io.RawIOBase):
    """The end of a remote zip file: enough to list it without downloading 800 MB."""

    def __init__(self, url, keep=1_200_000):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.start, self.at = self.size - keep, 0
        self.data = get(url, self.start)

    def seekable(self):
        return True

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def tell(self):
        return self.at

    def read(self, n=-1):
        i = self.at - self.start
        part = self.data[i:] if n < 0 else self.data[i : i + n]
        self.at += len(part)
        return part


def main():
    (DATA / "pretrained").mkdir(parents=True, exist_ok=True)
    (DATA / "photos").mkdir(exist_ok=True)
    for name, (url, digest) in WEIGHTS.items():
        path = DATA / "pretrained" / f"{name}.safetensors"
        if not path.exists():
            data = get(url)
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"{name}: the download has another SHA-256")
            path.write_bytes(data)
    names = sorted(n for n in zipfile.ZipFile(_Tail(f"{COCO}/zips/val2017.zip")).namelist() if n.endswith(".jpg"))

    def photo(n):
        path = DATA / "photos" / Path(n).name
        if not path.exists():
            path.write_bytes(get(f"{COCO}/{n}"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(photo, names[:100]))
    print("ready:", DATA)


if __name__ == "__main__":
    main()
