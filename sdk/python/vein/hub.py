# SPDX-License-Identifier: MIT OR Apache-2.0
"""Model files by name, from a folder on this computer first.

    net = vein.hub.load("mobilenet.safetensors")

Nothing is downloaded unless you say so, and then only a file whose SHA-256 you know:

    net = vein.hub.load("mobilenet.safetensors", url="https://...", sha256="55ea...", download=True)

Reads what ``Library.load`` reads: safetensors with ``vein.graph``, ``.vein``, GGUF and ONNX. Files
in PyTorch's pickle format are refused, because opening one can run code.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Optional, Union

from .bridge import Library, Model

PICKLES = (".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle")
_CHUNK = 1 << 20


class HubError(RuntimeError):
    """The file is missing, isn't the one that was asked for, or has a format that is refused."""


def folder() -> Path:
    """Where model files are kept: ``$VEIN_HOME``, or ``~/.cache/vein``."""
    return Path(os.environ.get("VEIN_HOME") or Path.home() / ".cache" / "vein")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(_CHUNK):
            h.update(part)
    return h.hexdigest()


def _download(url: str, sha256: str, to: Path, limit: int) -> None:
    from urllib.request import Request, urlopen

    if not url.startswith("https://"):
        raise HubError("the address must start with https://")
    to.parent.mkdir(parents=True, exist_ok=True)
    # Under another name until the digest is right, so a broken download is never found later.
    handle, name = tempfile.mkstemp(dir=to.parent, prefix=".part-")
    try:
        h, size = hashlib.sha256(), 0
        with os.fdopen(handle, "wb") as out, urlopen(Request(url, headers={"User-Agent": "vein"}), timeout=60) as r:
            while part := r.read(_CHUNK):
                size += len(part)
                if size > limit:
                    raise HubError(f"the download is larger than {limit} bytes; raise limit to allow it")
                h.update(part)
                out.write(part)
        if h.hexdigest() != sha256:
            raise HubError(f"the download has SHA-256 {h.hexdigest()}, not {sha256}")
        os.replace(name, to)
    except BaseException:
        os.unlink(name)
        raise


def find(
    name: str,
    *,
    root: Union[str, os.PathLike, None] = None,
    url: Optional[str] = None,
    sha256: Optional[str] = None,
    download: bool = False,
    limit: int = 1 << 30,
) -> Path:
    """The path of model file ``name`` in ``root`` (default: ``folder()``). See ``load``."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name):
        raise HubError(f"{name!r} is not a plain file name")
    if name.lower().endswith(PICKLES):
        raise HubError(f"{name}: pickle files can run code. Export the model to safetensors instead")
    if sha256 is not None:
        sha256 = sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise HubError("sha256 must be 64 hexadecimal digits")
    path = (Path(root) if root is not None else folder()) / name
    if path.is_file():
        if sha256 is not None and _digest(path) != sha256:
            raise HubError(f"{path} has another SHA-256. Delete it if you want it downloaded again")
        return path
    if not download:
        raise HubError(f"{path} does not exist. Pass url, sha256 and download=True to fetch it")
    if url is None or sha256 is None:
        raise HubError("a download needs both url and sha256")
    _download(url, sha256, path, limit)
    return path


def load(name: str, *, library: Optional[Library] = None, engine: str = "auto", **where) -> Model:
    """Loads model file ``name``. The other arguments are those of ``find``."""
    path = find(name, **where)
    return (library or Library()).load(path, engine)
