# SPDX-License-Identifier: MIT
"""Runs models in libvein. Needs NumPy only.

    import vein

    with vein.load("detector.safetensors") as net:
        for item in net.predict("street.jpg"):
            print(item.label, item.score, item.box)
        outputs = net.run(images)         # float32, NHWC
"""

from __future__ import annotations

import ctypes as ct
import os
import sys
import threading
from pathlib import Path
from typing import Iterator, NamedTuple, Optional, Union

import numpy as np

ABI_VERSION = 0x0001_0000  # VEIN_ABI_VERSION in vein.h
OK = 1  # 0 means the call trapped, so it is never success

_ERRORS = {
    -1: "a size or count does not fit the model or the limits",
    -2: "it was freed, or is in use on another thread",
    -3: "output buffer too small",
    -4: "the file says too little about the network, or in words not understood",
    -5: "a tensor's shape does not fit its layer",
    -6: "the graph names a tensor that is not in the file",
    -7: "not a valid safetensors file, or a dtype other than F32, F16 or BF16",
    -8: "damaged image",
    -9: "image format or feature not supported",
    -10: "over the pixel limit, or too many models loaded at once",
}

_ENGINES = ("auto", "core", "heme")  # vein_engine in vein.h

_BytesLike = Union[bytes, bytearray, memoryview]
_Source = Union[str, os.PathLike, _BytesLike]


class _CItem(ct.Structure):  # vein_item
    _fields_ = [(k, ct.c_float) for k in ("x0", "y0", "x1", "y1", "score")] + [
        ("class_id", ct.c_uint32), ("track", ct.c_uint64)]


class _CRecipe(ct.Structure):  # vein_recipe
    _fields_ = [("rule", ct.c_uint32)] + [
        (k, ct.c_float) for k in ("decay", "momentum", "average", "clip", "smoothing")]


# vein_item and vein_object as NumPy sees them
_ITEM = np.dtype([("box", np.float32, 4), ("score", np.float32), ("class_id", np.uint32), ("track", np.uint64)])
_OBJECT = np.dtype([("box", np.float32, 4), ("class_id", np.uint32), ("image", np.uint32)])


class VeinError(RuntimeError):
    """A libvein call failed. ``status`` is the ``vein_status`` value from vein.h."""

    def __init__(self, call: str, status: int, detail: str) -> None:
        super().__init__(f"{call}: {detail} (status {status})")
        self.status = status


def _find_library() -> str:
    if "VEIN_LIB" in os.environ:
        return os.environ["VEIN_LIB"]
    name = {"darwin": "libvein.dylib", "win32": "vein.dll"}.get(sys.platform, "libvein.so")
    here = Path(__file__).resolve().parent
    for folder in (here, here.parents[2] / "build"):
        if (folder / name).is_file():
            return str(folder / name)
    raise FileNotFoundError(f"{name} not found; build it (see README.md) or set VEIN_LIB to its path")


class Library:
    """A loaded libvein. Pass a path, or let it look in ``VEIN_LIB``, this package and build/."""

    def __init__(self, path: Union[str, os.PathLike, None] = None) -> None:
        self._c = c = ct.CDLL(os.fspath(path) if path is not None else _find_library())
        u8p, f32p, u32p = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_float), ct.POINTER(ct.c_uint32)
        u32, u64, size, i32, f32 = ct.c_uint32, ct.c_uint64, ct.c_size_t, ct.c_int32, ct.c_float
        u64p, text, items = ct.POINTER(u64), ct.c_char_p, ct.POINTER(_CItem)
        for name, result, args in (
            ("vein_abi_version", u32, []),
            ("vein_model_load", i32, [u8p, size, ct.POINTER(u64)]),
            ("vein_model_load_device", i32, [u8p, size, u32, ct.POINTER(u64)]),
            ("vein_model_load_engine", i32, [u8p, size, u32, ct.POINTER(u64)]),
            ("vein_model_engine", i32, [u64]),
            ("vein_model_shape", i32, [u64, u32p, size]),
            ("vein_model_run", i32, [u64, f32p, size, u32, f32p, size]),
            ("vein_model_free", i32, [u64]),
            ("vein_model_prepare", i32, [u64, u8p, size, f32p, size]),
            ("vein_image_size", i32, [u8p, size, u32p, u32p]),
            ("vein_image_decode_rgba", i32, [u8p, size, u32, u32, u8p, size]),
            ("vein_image_load", i32, [u8p, size, text, u32, u32, u32, u32, u64, f32p, size, f32p, size]),
            ("vein_model_output_shape", i32, [u64, u32, u32p, u32p, size]),
            ("vein_model_output", i32, [u64, u32, f32p, size]),
            ("vein_model_note", i32, [u64, u32, u8p, size, u64p]),
            ("vein_model_predict", i32, [u64, u8p, size, u32, u32, u32, f32, items, size, u32p]),
            ("vein_model_predict_file", i32, [u64, u8p, size, f32, items, size, u32p]),
            ("vein_video_open", i32, [u64, u32, u64p]),
            ("vein_video_next", i32, [u64, u8p, size, u32, u32, u32, f32, items, size, u32p]),
            ("vein_video_free", i32, [u64]),
            ("vein_trainer_open", i32, [u8p, size, ct.POINTER(_CRecipe), u64p]),
            ("vein_trainer_shape", i32, [u64, u32p, size, u64p]),
            ("vein_trainer_set_trained", i32, [u64, text, u32, u32p]),
            ("vein_trainer_new_head", i32, [u64, u32, u64]),
            ("vein_trainer_add_lora", i32, [u64, text, u32, f32, u64, u32p]),
            ("vein_trainer_set_note", i32, [u64, u32, text]),
            ("vein_trainer_learn_classes", i32, [u64, f32p, size, u32p, size, f32, f32p]),
            ("vein_trainer_learn_objects", i32, [u64, f32p, size, u32, ct.c_void_p, size, f32, f32p]),
            ("vein_trainer_export", i32, [u64, u32, u8p, size, u64p]),
            ("vein_trainer_model", i32, [u64, u64p]),
            ("vein_trainer_free", i32, [u64]),
            ("vein_file_convert", i32, [u8p, size, u32, u8p, size, u64p]),
            ("vein_file_reference", i32, [text, u32, u32, u32, u64, u8p, size, u64p]),
            ("blood_last_trap_msg", ct.c_char_p, []),
        ):
            fn = getattr(c, name)
            fn.restype, fn.argtypes = result, args
        have = c.vein_abi_version()
        if have >> 16 != ABI_VERSION >> 16 or have & 0xFFFF < ABI_VERSION & 0xFFFF:
            raise RuntimeError(f"libvein has ABI {have:#010x}; this module needs {ABI_VERSION:#010x}")

    def _sized(self, name: str, *args) -> bytes:
        """A result that is asked for twice: once for its size."""
        size = ct.c_uint64()
        status = getattr(self._c, name)(*args, None, 0, ct.byref(size))
        if status not in (OK, -3):
            self._check(name, status)
        out = np.empty(size.value, np.uint8)
        self._call(name, *args, _u8(out), out.size, ct.byref(size))
        return out.tobytes()

    def _call(self, name: str, *args) -> None:
        self._check(name, getattr(self._c, name)(*args))

    def _check(self, name: str, status: int) -> None:
        if status == OK:
            return
        if status == 0:
            msg = self._c.blood_last_trap_msg()
            raise VeinError(name, 0, "trapped: " + (msg.decode(errors="replace") if msg else "unknown"))
        raise VeinError(name, status, _ERRORS.get(status, "unknown error"))

    def load(self, source: Union[str, os.PathLike, _BytesLike], engine: str = "auto", *, device: str = "auto") -> "Model":
        """Loads a model from a path or from the bytes of a model file.

        ``engine`` is "auto", "core" or "heme". ``Model.engine`` tells which one is used.
        """
        if device not in ("auto", "edge", "gpu"):
            raise ValueError("device must be auto, edge or gpu")
        if device == "gpu":
            raise RuntimeError("GPU execution is unavailable")
        if engine not in _ENGINES:
            raise ValueError(f"engine must be one of {', '.join(_ENGINES)}")
        buf = _file(source)
        handle = ct.c_uint64()
        if engine == "auto":
            self._call("vein_model_load_device", _u8(buf), buf.size, int(device == "edge"), ct.byref(handle))
        else:
            self._call("vein_model_load_engine", _u8(buf), buf.size, _ENGINES.index(engine), ct.byref(handle))
        return Model(self, handle.value)

    def image_size(self, data: _BytesLike) -> tuple[int, int]:
        """``(width, height)`` from the file header, without decoding pixels."""
        buf = np.frombuffer(data, np.uint8)
        w, h = ct.c_uint32(), ct.c_uint32()
        self._call("vein_image_size", _u8(buf), buf.size, ct.byref(w), ct.byref(h))
        return w.value, h.value

    def decode_image(self, data: _BytesLike, size: "tuple[int, int] | None" = None) -> np.ndarray:
        """RGBA8 pixels, shape ``(height, width, 4)``. ``size`` is ``(width, height)``."""
        buf = np.frombuffer(data, np.uint8)
        w, h = size or self.image_size(data)
        out = np.empty((h, w, 4), np.uint8)
        self._call("vein_image_decode_rgba", _u8(buf), buf.size, w, h, _u8(out), out.size)
        return out


_default: Optional[Library] = None


def library() -> Library:
    """The libvein that ``vein.load`` and the rest of this package use."""
    global _default
    if _default is None:
        _default = Library()
    return _default


def load(source: _Source, engine: str = "auto", *, device: str = "auto") -> "Model":
    """Loads a model file. See ``Library.load``."""
    return library().load(source, engine, device=device)


def _file(source: _Source) -> np.ndarray:
    data = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    return np.frombuffer(data, np.uint8)


def _array(x, dtype) -> np.ndarray:
    """``x`` as a contiguous array. NumPy arrays and anything with DLPack, such as a PyTorch tensor
    on the CPU, are not copied unless their type or layout has to change."""
    if not isinstance(x, np.ndarray) and hasattr(x, "__dlpack__"):
        x = np.from_dlpack(x.detach() if hasattr(x, "detach") else x)
    return np.ascontiguousarray(x, dtype)


def _u8(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_uint8))


def _f32(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_float))


class Item(NamedTuple):
    """One class or one object."""

    box: "tuple[float, float, float, float]"  # left, top, right, bottom in pixels; all of it for a class
    score: float
    class_id: int
    label: str  # "" if the model file names no classes
    track: int  # the object's number in a followed video, or 0


class Result:
    """What a model saw in a picture, best first. Iterate over it for :class:`Item` values, or use
    the arrays ``boxes`` (N, 4), ``scores``, ``class_ids`` and ``tracks``."""

    def __init__(self, items: np.ndarray, labels: "list[str]") -> None:
        self.boxes, self.scores = items["box"], items["score"]
        self.class_ids, self.tracks = items["class_id"], items["track"]
        self._labels = labels

    def __len__(self) -> int:
        return len(self.scores)

    def __getitem__(self, i: int) -> Item:
        c = int(self.class_ids[i])
        return Item(tuple(map(float, self.boxes[i])), float(self.scores[i]), c,
                    self._labels[c] if c < len(self._labels) else "", int(self.tracks[i]))

    def __iter__(self) -> Iterator[Item]:
        return (self[i] for i in range(len(self)))

    def __repr__(self) -> str:
        return f"Result({list(self)})"


class _Handle:
    """Something in libvein that is freed once."""

    _free = ""

    def __init__(self, lib: Library, handle: int) -> None:
        self._lib, self._handle = lib, handle
        self._lock = threading.Lock()  # libvein refuses a second caller; wait for our turn instead

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib._call(self._free, self._handle)
                self._handle = 0

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # interpreter shutdown, or __init__ failed part-way
            pass


def _pixels(image) -> np.ndarray:
    p = _array(image, None)
    if p.dtype != np.uint8 or p.ndim != 3 or p.shape[2] not in (3, 4):
        raise ValueError(f"expected uint8 pixels of shape (H, W, 3) or (H, W, 4), got {p.dtype} {p.shape}")
    return p


def _least(min_score: Optional[float]) -> float:
    return -1.0 if min_score is None else float(min_score)


class Model(_Handle):
    """A network loaded in libvein. Use it as a context manager, or call ``close()``."""

    _free = "vein_model_free"

    def __init__(self, lib: Library, handle: int) -> None:
        super().__init__(lib, handle)
        dims, count = (ct.c_uint32 * 6)(), ct.c_uint32()
        lib._call("vein_model_shape", handle, dims, 6)
        self.input_shape: tuple[int, int, int] = tuple(dims[:3])
        self.output_shape: tuple[int, int, int] = tuple(dims[3:])
        self.engine = _ENGINES[lib._c.vein_model_engine(handle)]
        self.device = "edge"
        #: The shapes of all outputs, ``output_shape`` first.
        self.output_shapes: "list[tuple[int, int, int]]" = []
        while len(self.output_shapes) < max(count.value, 1):
            lib._call("vein_model_output_shape", handle, len(self.output_shapes), ct.byref(count), dims, 3)
            self.output_shapes.append(tuple(dims[:3]))
        self.preprocess, self.postprocess, labels = (
            lib._sized("vein_model_note", handle, which).decode() for which in (1, 2, 3))
        self.labels = labels.split("\n") if labels else []

    def run(self, images, out: Optional[np.ndarray] = None) -> np.ndarray:
        """``images`` is NHWC. Returns one flat row per image, of the first output.

        A contiguous float32 array, or a PyTorch tensor or other DLPack value on the CPU, is passed
        without a copy on the Python side. For an NCHW tensor use ``t.permute(0, 2, 3, 1)``, which
        has to be copied. ``out`` takes the result, so that a loop needs no new memory.
        """
        x = self._input(images)
        shape = (len(x), int(np.prod(self.output_shape)))
        if out is None:
            out = np.empty(shape, np.float32)
        elif out.shape != shape or out.dtype != np.float32 or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError(f"out must be a writeable contiguous float32 array of shape {shape}")
        with self._lock:
            self._lib._call("vein_model_run", self._handle, _f32(x), x.size, len(x), _f32(out), out.size)
        return out

    def run_all(self, images) -> "list[np.ndarray]":
        """Every output, each as (N, H, W, C)."""
        x = self._input(images)
        outs = [np.empty((len(x), *shape), np.float32) for shape in self.output_shapes]
        with self._lock:
            self._lib._call("vein_model_run", self._handle, _f32(x), x.size, len(x), _f32(outs[0]), outs[0].size)
            for i, y in enumerate(outs[1:], 1):
                self._lib._call("vein_model_output", self._handle, i, _f32(y), y.size)
        return outs

    def _input(self, images) -> np.ndarray:
        x = images if hasattr(images, "shape") else np.asarray(images)
        if len(x.shape) != 4 or tuple(x.shape[1:]) != self.input_shape or x.shape[0] == 0:
            raise ValueError(
                f"expected (N, {', '.join(map(str, self.input_shape))}) in NHWC, got {tuple(x.shape)}")
        return _array(x, np.float32)

    def predict(self, image, min_score: Optional[float] = None, limit: int = 300) -> Result:
        """What is in a picture: classes, or objects with their boxes.

        ``image`` is a path, the bytes of an image file, or uint8 RGB or RGBA pixels (H, W, 3 or 4).
        ``min_score`` None means the limit in the model file. At most ``limit`` answers are given.
        """
        items, count = np.zeros(limit, _ITEM), ct.c_uint32()
        rest = (_least(min_score), items.ctypes.data_as(ct.POINTER(_CItem)), limit, ct.byref(count))
        if isinstance(image, (str, os.PathLike, bytes, bytearray, memoryview)):
            buf = _file(image)
            with self._lock:
                self._lib._call("vein_model_predict_file", self._handle, _u8(buf), buf.size, *rest)
        else:
            p = _pixels(image)
            h, w, c = p.shape
            with self._lock:
                self._lib._call("vein_model_predict", self._handle, _u8(p), p.size, w, h, c, *rest)
        return Result(items[:count.value], self.labels)

    def video(self, follow: bool = False, limit: int = 300) -> "Video":
        """For many frames: keeps its buffers. ``follow`` numbers the objects."""
        return Video(self, follow, limit)

    def prepare(self, image: _Source) -> np.ndarray:
        """Decodes one image file and prepares it as the model file says (``vein.pre``).

        Returns shape ``(1, H, W, C)``, ready for :meth:`run`; ``np.concatenate`` several for a batch.
        """
        buf = _file(image)
        out = np.empty((1, *self.input_shape), np.float32)
        with self._lock:
            self._lib._call("vein_model_prepare", self._handle, _u8(buf), buf.size, _f32(out), out.size)
        return out


class Video(_Handle):
    """The frames of one video or camera. Made by :meth:`Model.video`."""

    _free = "vein_video_free"

    def __init__(self, model: Model, follow: bool, limit: int) -> None:
        handle = ct.c_uint64()
        model._lib._call("vein_video_open", model._handle, int(follow), ct.byref(handle))
        super().__init__(model._lib, handle.value)
        self._model, self._items = model, np.zeros(limit, _ITEM)

    def next(self, frame, min_score: Optional[float] = None) -> Result:
        """``frame`` is uint8 RGB or RGBA pixels, (H, W, 3 or 4)."""
        p, count = _pixels(frame), ct.c_uint32()
        h, w, c = p.shape
        with self._lock, self._model._lock:
            self._lib._call("vein_video_next", self._handle, _u8(p), p.size, w, h, c, _least(min_score),
                            self._items.ctypes.data_as(ct.POINTER(_CItem)), len(self._items), ct.byref(count))
            return Result(self._items[:count.value].copy(), self._model.labels)
