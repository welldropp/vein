# SPDX-License-Identifier: MIT
"""Read image records from manifests and paired WebDataset members."""
import csv
import json
import tarfile
from pathlib import Path

import numpy as np


def _target(record, task):
    if task == "classify":
        value = record["label"]
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError("class must be a nonnegative integer")
        return value
    rows = record["objects"]
    if isinstance(rows, str):
        rows = json.loads(rows)
    if rows == []:
        return np.empty((0, 5), np.float32)
    a = np.asarray(rows, np.float64)
    if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all():
        raise ValueError("expected rows of x0 y0 x1 y1 class")
    labels = a[:, 4]
    if (np.any(a[:, 2:4] <= a[:, :2]) or np.any(labels < 0)
            or np.any(labels >= 2**24) or np.any(labels != np.floor(labels))
            or np.any(np.abs(a) > np.finfo(np.float32).max)):
        raise ValueError("invalid object or label")
    return a.astype(np.float32)


def records(path, kind, task, image_root=None):
    path = Path(path)
    if kind == "webdataset":
        if image_root is not None:
            raise ValueError("tar shards contain their own images")
        for shard in sorted(path.glob("*.tar")) if path.is_dir() else [path]:
            with tarfile.open(shard, "r:*") as archive:
                pairs = {}
                for member in archive:
                    key, _, suffix = member.name.rpartition(".")
                    suffix = suffix.lower()
                    if not member.isfile() or suffix not in ("png", "jpg", "jpeg", "json", "cls"):
                        continue
                    role = "target" if suffix in ("json", "cls") else "image"
                    pair = pairs.setdefault(key, {})
                    if role in pair or member.size > 64 * 1024 * 1024:
                        raise ValueError("duplicate or oversized shard member")
                    pair[role] = member
                for pair in pairs.values():
                    if len(pair) != 2:
                        raise ValueError("incomplete image and annotation pair")
                    meta = pair["target"]
                    with archive.extractfile(meta) as f:
                        record = json.load(f)
                    if meta.name.lower().endswith(".cls"):
                        record = {"label": record}
                    with archive.extractfile(pair["image"]) as f:
                        yield f.read(), _target(record, task)
        return
    root = Path(image_root or path.parent).resolve()
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f) if kind == "csv" else (json.loads(line) for line in f if line.strip())
        for row in rows:
            image = (root / row["image"]).resolve()
            if root not in image.parents:
                raise ValueError("image is outside the dataset root")
            yield image, _target(row, task)
