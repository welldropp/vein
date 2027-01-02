# SPDX-License-Identifier: MIT
"""Pictures for training, read by several threads.

    photos = vein.ImageFolder("flowers")                  # one folder for each class
    loader = vein.DataLoader(photos, (224, 224), "resize 224 224;mean 0.5;std 0.5", batch_size=32)
    for images, labels in loader: ...
"""
from __future__ import annotations

import collections
import ctypes as ct
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

import numpy as np

from .adapters.dense import DenseTarget, SemanticTarget, dense_target
from .bridge import Library, _f32, _u8, library

ENDINGS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".ppm", ".tif", ".tiff", ".tga", ".qoi")
_VARY = {"flip": 1, "crop": 2, "colour": 4}  # vein_vary in vein.h


class ImageFolder:
    """Pictures sorted into one folder per class. Items are ``(path, class number)``."""

    def __init__(self, root: Union[str, os.PathLike]) -> None:
        folders = sorted(p for p in Path(root).iterdir() if p.is_dir())
        self.classes = [p.name for p in folders]
        self.items = [(p, i) for i, d in enumerate(folders)
                      for p in sorted(d.rglob("*")) if p.suffix.lower() in ENDINGS]
        if not self.items:
            raise ValueError(f"no pictures in the folders of {root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


class CocoObjects:
    """Objects from a COCO JSON file. Items are ``(path, objects)``, where ``objects`` has a row
    ``x0 y0 x1 y1 class`` for each one. Classes are numbered from 0 in the order of their COCO ids.
    Crowds are left out."""

    def __init__(self, annotations: Union[str, os.PathLike], images: Union[str, os.PathLike]) -> None:
        data = json.loads(Path(annotations).read_text(encoding="utf-8"))
        kinds = sorted(data["categories"], key=lambda c: c["id"])
        self.classes = [c["name"] for c in kinds]
        number = {c["id"]: i for i, c in enumerate(kinds)}
        rows = collections.defaultdict(list)
        for a in data["annotations"]:
            x, y, w, h = a["bbox"]
            if not a.get("iscrowd") and w > 0 and h > 0:
                rows[a["image_id"]].append((x, y, x + w, y + h, number[a["category_id"]]))
        folder = Path(images).resolve()
        self.items = []
        for image in data["images"]:
            path = (folder / image["file_name"]).resolve()
            if folder not in path.parents:
                raise ValueError(f"{image['file_name']!r} is outside the picture folder")
            self.items.append((path, np.array(rows[image["id"]], np.float32).reshape(-1, 5)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


class DataLoader:
    """Batches of prepared pictures: ``(images, labels)``, or ``(images, objects)`` for a detector.

    ``samples`` is anything with a length whose items are ``(path or bytes, class number)`` or
    ``(path or bytes, rows of x0 y0 x1 y1 class)``. ``images`` is float32, NHWC. Boxes come out in
    pixels of the input. ``size`` is ``(height, width)`` and ``steps`` is written like ``vein.pre``.
    ``vary`` picks random changes: "flip", "crop", "colour". The same ``seed`` gives the same
    pictures in the same order, whatever the number of ``workers``; every pass differs.
    """

    def __init__(
        self,
        samples: Sequence,
        size: "tuple[int, int]",
        steps: str,
        *,
        batch_size: int = 16,
        shuffle: bool = True,
        drop_last: bool = False,
        vary: Sequence[str] = (),
        channels: int = 3,
        seed: int = 0,
        workers: Optional[int] = None,
        ahead: int = 2,
        lib: Optional[Library] = None,
    ) -> None:
        if batch_size < 1 or ahead < 1 or (workers is not None and workers < 1):
            raise ValueError("batch_size, ahead and workers must be at least 1")
        if unknown := set(vary) - set(_VARY):
            raise ValueError(f"vary knows {', '.join(_VARY)}, not {', '.join(sorted(unknown))}")
        self.samples, self.size, self.steps = samples, size, steps
        self.batch_size, self.shuffle, self.drop_last = batch_size, shuffle, drop_last
        self.channels, self.seed, self.ahead = channels, seed, ahead
        self.workers = workers or min(8, os.cpu_count() or 1)
        self.passes = 0
        self._vary = sum(_VARY[v] for v in set(vary))
        self._lib = lib or library()

    def __len__(self) -> int:
        n = len(self.samples)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator:
        rng = np.random.default_rng([self.seed, self.passes])
        self.passes += 1
        order = rng.permutation(len(self.samples)) if self.shuffle else np.arange(len(self.samples))
        seeds = rng.integers(0, 2**63, len(order), np.uint64)
        waiting: collections.deque = collections.deque()
        with ThreadPoolExecutor(self.workers) as pool:
            try:
                for b in range(len(self)):
                    part = slice(b * self.batch_size, (b + 1) * self.batch_size)
                    images = np.empty((len(order[part]), *self.size, self.channels), np.float32)
                    jobs = [pool.submit(self._one, int(i), int(s), images[k])
                            for k, (i, s) in enumerate(zip(order[part], seeds[part]))]
                    waiting.append((images, jobs))
                    if len(waiting) > self.ahead:
                        yield self._finish(*waiting.popleft())
                while waiting:
                    yield self._finish(*waiting.popleft())
            finally:  # also when the caller stops early
                for _, jobs in waiting:
                    for j in jobs:
                        j.cancel()

    def _finish(self, images, jobs):
        targets = [j.result() for j in jobs]
        return images, targets if isinstance(targets[0], (np.ndarray, dict)) else np.array(targets, np.uint32)

    def _one(self, i: int, seed: int, out: np.ndarray):
        source, target = self.samples[i]
        data = np.frombuffer(source if isinstance(source, bytes) else Path(source).read_bytes(), np.uint8)
        dense = target if isinstance(target, (DenseTarget, SemanticTarget)) else None
        if dense is not None:
            steps = [step.split() for step in self.steps.split(";") if step.strip()]
            geometry = [step for step in steps if step[0] not in ("mean", "std", "bgr")]
            if self._vary or geometry != [["resize", *map(str, self.size)]]:
                raise ValueError("mask and pose batches require exact resize without random transforms")
            target = dense.objects if isinstance(dense, DenseTarget) else []
        whole = isinstance(target, (int, np.integer))
        rows = np.zeros((0, 5), np.float32) if whole else np.array(target, np.float32).reshape(-1, 5)
        boxes = np.ascontiguousarray(rows[:, :4])
        try:
            self._lib._call("vein_image_load", _u8(data), data.size, self.steps.encode(), *self.size,
                            self.channels, self._vary, seed, _f32(boxes), boxes.size, _f32(out), out.size)
        except RuntimeError as e:
            e.args = (f"{'sample ' + str(i) if isinstance(source, bytes) else source}: {e}",)
            raise
        if whole:
            return int(target)
        rows[:, :4] = boxes
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        return dense.prepare(self.size, rows, keep) if dense is not None else rows[keep]


class Dataset:
    """A dataset of image sources and classification or detection targets.

    For imported annotations, classes follow the source dataset's category
    order and boxes use absolute pixel coordinates.
    """

    def __init__(self, items, classes, *, annotations=None):
        self.items = list(items)
        self.classes = list(classes)
        self.annotations = annotations

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    @classmethod
    def from_lofop(cls, dataset, *, task="detect", format=None, **options):
        """Adapt a LOFOP dataset after its format reader has loaded it.

        The original source samples remain available in annotations. Detection
        batches use box labels. Use segment or pose for per-instance targets.
        """
        if task not in ("detect", "classify", "pose", "segment"):
            raise ValueError("task must be detect, classify, pose or segment")
        if format == "masks":
            if task != "segment" or "image_root" not in options:
                raise ValueError("masks require task=segment and image_root")
            root = Path(options.pop("image_root")).resolve()
            masks = Path(dataset).resolve()
            classes = options.pop("classes", ())
            if options or not root.is_dir() or not masks.is_dir() or root == masks:
                raise ValueError("expected separate image and mask directories")
            pairs = []
            for image in sorted(root.rglob("*")):
                if not image.is_file() or image.suffix.lower() not in ENDINGS:
                    continue
                mask = (masks / image.relative_to(root).with_suffix(".png")).resolve()
                if root not in image.resolve().parents or masks not in mask.parents or not mask.is_file():
                    raise ValueError("invalid or missing mask pair")
                pairs.append((image, SemanticTarget(mask)))
            return cls(pairs, classes)
        if format in ("csv", "jsonl", "webdataset"):
            if task in ("pose", "segment"):
                raise ValueError("dense targets require annotated samples or COCO JSON")
            from .adapters.records import records

            classes = options.pop("classes", ())
            return cls(records(dataset, format, task, **options), classes)
        if format == "imagefolder":
            if task != "classify" or options:
                raise ValueError("imagefolder requires task=classify and no reader options")
            images = ImageFolder(dataset)
            return cls(images, images.classes)
        if format is not None:
            from lofop.data.manager import load_dataset

            dataset = load_dataset(format, dataset, **options)
        elif options:
            raise ValueError("format is required with reader options")
        categories = list(dataset.categories)
        classes = [cat.name for cat in categories]
        ids = {cat.id: i for i, cat in enumerate(categories)}
        if len(ids) != len(categories) or len(set(classes)) != len(classes):
            raise ValueError("dataset categories must be unique")
        root = Path(dataset.image_root).resolve() if dataset.image_root is not None else None
        items = []
        for sample in dataset.samples:
            path = Path(dataset.image_path(sample)).resolve()
            if root is not None and root not in path.parents:
                raise ValueError("image is outside the dataset root")
            rows = []
            accepted = []
            for ann in sample.annotations:
                if ann.is_crowd:
                    continue
                x0, y0, x1, y1 = ann.bbox
                if not np.isfinite([x0, y0, x1, y1]).all():
                    raise ValueError("invalid bounding box")
                if ann.category_id not in ids:
                    raise ValueError("unknown category")
                if x1 > x0 and y1 > y0:
                    accepted.append(ann)
                    rows.append((x0, y0, x1, y1, ids[ann.category_id]))
            if task == "classify":
                labels = {int(row[4]) for row in rows}
                if len(labels) != 1:
                    raise ValueError("classification requires exactly one class per image")
                target = labels.pop()
            else:
                target = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
                if task in ("pose", "segment"):
                    target = dense_target(task, sample, target, accepted)
            items.append((path, target))
        return cls(items, classes, annotations=dataset)
