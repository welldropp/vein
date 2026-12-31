# SPDX-License-Identifier: MIT
"""Training in libvein. PyTorch is not needed.

    tuner = vein.FineTuner("mobilenet.safetensors", photos.classes)
    tuner.fit(loader, epochs=3, rate=1e-3)
    tuner.save("flowers.safetensors")
"""
from __future__ import annotations

import ctypes as ct
import math
import os
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Union

import numpy as np

from .bridge import _OBJECT, Library, Model, _array, _CRecipe, _f32, _file, _Handle, _Source, _u8, library

KINDS = {"f32": 1, "f16": 2, "onnx": 3, "gguf": 4, "vein": 5, "run": 6}  # vein_file_kind in vein.h
_ENDINGS = {".onnx": "onnx", ".gguf": "gguf", ".vein": "vein", ".safetensors": "f32"}
_NOTES = {"preprocess": 1, "postprocess": 2, "labels": 3}


def _kind(kind: Optional[str], path=None) -> int:
    if kind is None:
        kind = _ENDINGS.get(Path(path).suffix.lower(), "f32")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    return KINDS[kind]


def _write(path: Union[str, os.PathLike], data: bytes) -> None:
    """Writes next to the target first, so a crash never leaves half a file."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def reference(name: str, classes: int, size: "tuple[int, int]" = (224, 224), *, seed: int = 0,
              lib: Optional[Library] = None) -> bytes:
    """A network with fresh weights, as a model file. ``size`` is (height, width).

    Names: resnet18, resnet50, mobilenet_v2, mobilenet_v3_small, mobilenet_v3_large, vit_b_16, and
    the detectors fcos_resnet18 and fcos_resnet50.
    """
    return (lib or library())._sized("vein_file_reference", name.encode(), classes, *size, seed)


def convert(source: _Source, path: Union[str, os.PathLike], kind: Optional[str] = None, *,
            lib: Optional[Library] = None) -> None:
    """Writes a model file as another kind: f32, f16, onnx, gguf or vein. Without ``kind``, the
    ending of ``path`` decides."""
    buf = _file(source)
    _write(path, (lib or library())._sized("vein_file_convert", _u8(buf), buf.size, _kind(kind, path)))


def warm_cosine(step: int, steps: int, warm: int) -> float:
    """The share of the highest rate at ``step``: up in a line for ``warm`` steps, then down in half
    a cosine wave to almost nothing at the end."""
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


class Trainer(_Handle):
    """Trains a model file, or goes on with a run saved by ``save(path, "run")``.

    ``rule`` is "adamw" or "sgd". ``average`` above 0 keeps a running average of the weights, with
    this share kept at each step; models and files then hold the average. ``clip`` shortens long
    gradients, and ``smoothing`` takes that share of the certainty out of the labels.
    """

    _free = "vein_trainer_free"

    def __init__(self, source: _Source, *, rule: str = "adamw", decay: float = 0.01, momentum: float = 0.9,
                 average: float = 0.0, clip: float = 0.0, smoothing: float = 0.0,
                 lib: Optional[Library] = None) -> None:
        rules = {"adamw": 1, "sgd": 2}
        if rule not in rules:
            raise ValueError("rule must be adamw or sgd")
        lib, handle, buf = lib or library(), ct.c_uint64(), _file(source)
        recipe = _CRecipe(rules[rule], decay, momentum, average, clip, smoothing)
        lib._call("vein_trainer_open", _u8(buf), buf.size, ct.byref(recipe), ct.byref(handle))
        super().__init__(lib, handle.value)

    def _shape(self) -> "tuple[list[int], int]":
        dims, steps = (ct.c_uint32 * 6)(), ct.c_uint64()
        self._do("vein_trainer_shape", dims, 6, ct.byref(steps))
        return list(dims), steps.value

    def _do(self, name: str, *args) -> None:
        with self._lock:
            self._lib._call(name, self._handle, *args)

    @property
    def input_shape(self) -> "tuple[int, int, int]":
        return tuple(self._shape()[0][:3])

    @property
    def output_shape(self) -> "tuple[int, int, int]":
        return tuple(self._shape()[0][3:])

    @property
    def steps(self) -> int:
        """Steps taken, those before a resume included."""
        return self._shape()[1]

    def freeze(self, prefix: str = "") -> int:
        """Stops training the tensors whose names start with ``prefix``. Returns how many changed."""
        n = ct.c_uint32()
        self._do("vein_trainer_set_trained", prefix.encode(), 0, ct.byref(n))
        return n.value

    def unfreeze(self, prefix: str = "") -> int:
        n = ct.c_uint32()
        self._do("vein_trainer_set_trained", prefix.encode(), 1, ct.byref(n))
        return n.value

    def new_head(self, classes: int, *, seed: int = 0) -> None:
        """Replaces the last layer by a fresh one for ``classes`` classes."""
        self._do("vein_trainer_new_head", classes, seed)

    def add_lora(self, prefix: str = "", *, rank: int = 8, alpha: float = 8.0, seed: int = 0) -> int:
        """Freezes the matching layers and trains small matrices beside them. Returns how many.
        A head from ``new_head`` is left alone."""
        n = ct.c_uint32()
        self._do("vein_trainer_add_lora", prefix.encode(), rank, alpha, seed, ct.byref(n))
        return n.value

    def note(self, *, preprocess: Optional[str] = None, postprocess: Optional[str] = None,
             labels: Optional[Sequence[str]] = None) -> None:
        """What the saved file says about pictures, answers and class names."""
        if labels is not None and any("\n" in name for name in labels):
            raise ValueError("a label may not contain a line break")
        texts = {"preprocess": preprocess, "postprocess": postprocess,
                 "labels": None if labels is None else "\n".join(labels)}
        for name, text in texts.items():
            if text is not None:
                self._do("vein_trainer_set_note", _NOTES[name], text.encode())

    def step(self, images, targets, rate: float) -> float:
        """One step. ``images`` is float32 NHWC. ``targets`` is a class number for each image, or for
        a detector a list with one array of ``x0 y0 x1 y1 class`` rows for each. Returns the loss."""
        x, loss = _array(images, np.float32), ct.c_float()
        if isinstance(targets, (list, tuple)) and len(targets) and not np.isscalar(targets[0]):
            if len(targets) != len(x):
                raise ValueError(f"{len(x)} images but {len(targets)} lists of objects")
            objects = np.zeros(sum(len(t) for t in targets), _OBJECT)
            at = 0
            for i, t in enumerate(targets):
                rows, to = np.asarray(t, np.float32).reshape(-1, 5), at + len(t)
                objects["box"][at:to], objects["class_id"][at:to], objects["image"][at:to] = rows[:, :4], rows[:, 4], i
                at = to
            self._do("vein_trainer_learn_objects", _f32(x), x.size, len(x),
                     objects.ctypes.data_as(ct.c_void_p), len(objects), rate, ct.byref(loss))
        else:
            y = _array(np.asarray(targets) if isinstance(targets, (list, tuple)) else targets, np.uint32)
            if y.shape != (len(x),):
                raise ValueError(f"{len(x)} images but labels of shape {y.shape}")
            self._do("vein_trainer_learn_classes", _f32(x), x.size, y.ctypes.data_as(ct.POINTER(ct.c_uint32)),
                     y.size, rate, ct.byref(loss))
        return loss.value

    def fit(self, loader: Iterable, *, epochs: int = 1, rate: float = 1e-3, warm: Optional[int] = None,
            on_step: Optional[Callable[[int, float], None]] = None) -> "list[float]":
        """Goes through ``loader`` ``epochs`` times, with the rate of :func:`warm_cosine`. Returns the
        mean loss of each pass. ``warm`` steps default to a twentieth of all."""
        total = epochs * len(loader)
        if total == 0:
            raise ValueError("the loader has no batches")
        warm, done, means = total // 20 if warm is None else warm, 0, []
        for _ in range(epochs):
            losses = []
            for images, targets in loader:
                loss = self.step(images, targets, rate * warm_cosine(done, total, warm))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"the loss is {loss} at step {done}; try a lower rate or clip")
                losses.append(loss)
                done += 1
                if on_step:
                    on_step(done, loss)
            means.append(float(np.mean(losses)))
        return means

    def model(self) -> Model:
        """The network as it is now. Later steps don't change it."""
        handle = ct.c_uint64()
        self._do("vein_trainer_model", ct.byref(handle))
        return Model(self._lib, handle.value)

    def to_bytes(self, kind: str = "f32") -> bytes:
        with self._lock:
            return self._lib._sized("vein_trainer_export", self._handle, _kind(kind))

    def save(self, path: Union[str, os.PathLike], kind: Optional[str] = None) -> None:
        """Writes f32, f16, onnx, gguf, vein, or "run", which ``Trainer`` can go on with. Without
        ``kind``, the ending of ``path`` decides."""
        code = _kind(kind, path)
        _write(path, self.to_bytes(next(k for k, v in KINDS.items() if v == code)))


class FineTuner(Trainer):
    """Teaches a trained network new classes: everything is frozen but a fresh last layer.

    Call ``unfreeze()`` for a second round at a lower rate. With ``lora`` above 0, small matrices of
    that rank beside every layer are trained too.
    """

    def __init__(self, source: _Source, classes: Union[int, Sequence[str]], *, lora: int = 0, seed: int = 0,
                 **recipe) -> None:
        super().__init__(source, **recipe)
        self.freeze()
        self.new_head(classes if isinstance(classes, int) else len(classes), seed=seed)
        if lora:
            self.add_lora(rank=lora, alpha=float(lora), seed=seed)
        self.note(postprocess="classify", labels=[] if isinstance(classes, int) else classes)


def accuracy(model: Model, loader: Iterable) -> float:
    """The share of pictures whose highest output is the right class."""
    right = seen = 0
    for images, labels in loader:
        right += int((model.run(images).argmax(1) == labels).sum())
        seen += len(labels)
    return right / seen
