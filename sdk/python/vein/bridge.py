# SPDX-License-Identifier: MIT OR Apache-2.0
"""Runs models in libvein. Needs NumPy only.

    from vein import Library, export_model

    export_model(model, (1, 28, 28), "digits.safetensors")    # see export_fx.py
    with Library().load("digits.safetensors") as net:
        logits = net.run(images)          # float32, NHWC

"""

from __future__ import annotations

import ctypes as ct
import os
import sys
import threading
from pathlib import Path
from typing import Union

import numpy as np

ABI_VERSION = 0x0000_0003  # VEIN_ABI_VERSION in vein.h
OK = 1  # 0 means the call trapped, so it is never success

_ERRORS = {
    -1: "a size or count does not fit the model or the limits",
    -2: "the model was freed, or is in use on another thread",
    -3: "output buffer too small",
    -4: "the vein.input, vein.graph or vein.pre metadata is missing or not understood",
    -5: "a tensor's shape does not fit its layer",
    -6: "the graph names a tensor that is not in the file",
    -7: "not a valid safetensors file, or a dtype other than F32, F16 or BF16",
    -8: "damaged image",
    -9: "image format or feature not supported",
    -10: "over the pixel limit, or too many models loaded",
}

_ENGINES = ("auto", "core", "heme")  # vein_engine in vein.h

_BytesLike = Union[bytes, bytearray, memoryview]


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
        u32, u64, size, i32 = ct.c_uint32, ct.c_uint64, ct.c_size_t, ct.c_int32
        for name, result, args in (
            ("vein_abi_version", u32, []),
            ("vein_model_load", i32, [u8p, size, ct.POINTER(u64)]),
            ("vein_model_load_engine", i32, [u8p, size, u32, ct.POINTER(u64)]),
            ("vein_model_engine", i32, [u64]),
            ("vein_model_shape", i32, [u64, u32p, size]),
            ("vein_model_run", i32, [u64, f32p, size, u32, f32p, size]),
            ("vein_model_free", i32, [u64]),
            ("vein_model_prepare", i32, [u64, u8p, size, f32p, size]),
            ("vein_image_size", i32, [u8p, size, u32p, u32p]),
            ("vein_image_decode_rgba", i32, [u8p, size, u32, u32, u8p, size]),
            ("blood_last_trap_msg", ct.c_char_p, []),
        ):
            fn = getattr(c, name)
            fn.restype, fn.argtypes = result, args
        have = c.vein_abi_version()
        if have >> 16 != ABI_VERSION >> 16 or have & 0xFFFF < ABI_VERSION & 0xFFFF:
            raise RuntimeError(f"libvein has ABI {have:#010x}; this module needs {ABI_VERSION:#010x}")

    def _call(self, name: str, *args) -> None:
        status = getattr(self._c, name)(*args)
        if status == OK:
            return
        if status == 0:
            msg = self._c.blood_last_trap_msg()
            raise VeinError(name, 0, "trapped: " + (msg.decode(errors="replace") if msg else "unknown"))
        raise VeinError(name, status, _ERRORS.get(status, "unknown error"))

    def load(self, source: Union[str, os.PathLike, _BytesLike], engine: str = "auto") -> "Model":
        """Loads a model from a path or from the bytes of a safetensors file.

        ``engine`` is "auto", "core" or "heme". ``Model.engine`` tells which one is used.
        """
        if engine not in _ENGINES:
            raise ValueError(f"engine must be one of {', '.join(_ENGINES)}")
        data = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
        buf = np.frombuffer(data, np.uint8)
        handle = ct.c_uint64()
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


def _u8(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_uint8))


def _f32(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_float))


class Model:
    """A network loaded in libvein. Use it as a context manager, or call ``close()``."""

    def __init__(self, lib: Library, handle: int) -> None:
        self._lib, self._handle = lib, handle
        self._lock = threading.Lock()  # libvein refuses a second caller; wait for our turn instead
        dims = (ct.c_uint32 * 6)()
        lib._call("vein_model_shape", handle, dims, 6)
        self.input_shape: tuple[int, int, int] = tuple(dims[:3])
        self.output_shape: tuple[int, int, int] = tuple(dims[3:])
        self.engine = _ENGINES[lib._c.vein_model_engine(handle)]

    def run(self, images: np.ndarray) -> np.ndarray:
        """``images`` is NHWC. Returns one flat row per image.

        A C-contiguous float32 array is passed without a copy on the Python side. For a PyTorch
        NCHW tensor use ``t.permute(0, 2, 3, 1).numpy()``.
        """
        x = np.asarray(images)
        if x.ndim != 4 or x.shape[1:] != self.input_shape or len(x) == 0:
            raise ValueError(f"expected (N, {', '.join(map(str, self.input_shape))}) in NHWC, got {x.shape}")
        x = np.ascontiguousarray(x, np.float32)
        out = np.empty((len(x), int(np.prod(self.output_shape))), np.float32)
        with self._lock:
            self._lib._call("vein_model_run", self._handle, _f32(x), x.size, len(x), _f32(out), out.size)
        return out

    def prepare(self, image: _BytesLike) -> np.ndarray:
        """Decodes one image file and prepares it as the model file says (``vein.pre``).

        Returns shape ``(1, H, W, C)``, ready for :meth:`run`; ``np.concatenate`` several for a batch.
        """
        buf = np.frombuffer(image, np.uint8)
        out = np.empty((1, *self.input_shape), np.float32)
        with self._lock:
            self._lib._call("vein_model_prepare", self._handle, _u8(buf), buf.size, _f32(out), out.size)
        return out

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, 0
            if handle:
                self._lib._call("vein_model_free", handle)

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # interpreter shutdown, or __init__ failed part-way
            pass
