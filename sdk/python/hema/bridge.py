# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch to Hema: export a trained model to safetensors, then run it in libhema.

    from hema.bridge import Library, export_sequential

    export_sequential(model, (1, 28, 28), "digits.safetensors")
    with Library().load("digits.safetensors") as net:
        logits = net.run(images)          # float32, NHWC

The file keeps PyTorch's tensor names and layout, so ``model.load_state_dict(load_file(path))``
still works. Only exporting needs PyTorch and safetensors; running needs NumPy alone.
"""

from __future__ import annotations

import ctypes as ct
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np

if TYPE_CHECKING:
    import torch

ABI_VERSION = 0x0000_0001  # HEMA_ABI_VERSION in hema.h
OK = 1  # 0 means the call trapped, so it is never success

_ERRORS = {
    -1: "a size or count does not fit the model or the limits",
    -2: "the model was freed, or is in use on another thread",
    -3: "output buffer too small",
    -4: "the hema.input or hema.graph metadata is missing or not understood",
    -5: "a tensor's shape does not fit its layer",
    -6: "the graph names a tensor that is not in the file",
    -7: "not a valid safetensors file, or a dtype other than F32, F16 or BF16",
    -8: "damaged image",
    -9: "image format or feature not supported",
    -10: "over the pixel limit, or too many models loaded",
}

_BytesLike = Union[bytes, bytearray, memoryview]


class HemaError(RuntimeError):
    """A libhema call failed. ``status`` is the ``hema_status`` value from hema.h."""

    def __init__(self, call: str, status: int, detail: str) -> None:
        super().__init__(f"{call}: {detail} (status {status})")
        self.status = status


class ExportError(ValueError):
    """The PyTorch model uses something Hema cannot run yet."""


# --------------------------------------------------------------------------------- exporting


def _pair(v) -> tuple:
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def _conv(name: str, m) -> str:
    k = _pair(m.kernel_size)
    pad = tuple(n // 2 for n in k) if m.padding == "same" else m.padding
    ok = (
        k[0] == k[1]
        and k[0] % 2 == 1
        and pad != "valid"
        and _pair(pad) == (k[0] // 2, k[0] // 2)
        and _pair(m.stride) == (1, 1)
        and _pair(m.dilation) == (1, 1)
        and m.groups == 1
        and m.padding_mode == "zeros"
    )
    if not ok:
        raise ExportError(
            f"{name}: Conv2d must have an odd square kernel, stride 1, same-size zero padding, "
            f"no dilation and one group; got {m}"
        )
    return f"conv2d {name}.weight " + (f"{name}.bias" if m.bias is not None else "-")


def _graph(model: "torch.nn.Module") -> str:
    from torch import nn

    steps: list[str] = []
    flat = False

    def walk(prefix: str, seq: "nn.Sequential") -> None:
        nonlocal flat
        for key, m in seq.named_children():
            name = prefix + key
            # Exact types: a subclass may override forward(), and exporting it would be a guess.
            kind = type(m)
            if kind is nn.Sequential:
                walk(name + ".", m)
            elif kind is nn.Conv2d:
                if flat:
                    raise ExportError(f"{name}: Conv2d after Flatten")
                steps.append(_conv(name, m))
            elif kind is nn.ReLU:
                steps.append("relu")
            elif kind is nn.MaxPool2d:
                shape = (_pair(m.kernel_size), _pair(m.stride), _pair(m.padding), _pair(m.dilation))
                if flat or shape != ((2, 2), (2, 2), (0, 0), (1, 1)) or m.ceil_mode or m.return_indices:
                    raise ExportError(f"{name}: only MaxPool2d(2) before Flatten is supported; got {m}")
                steps.append("maxpool2")
            elif kind is nn.Flatten:
                if m.start_dim != 1 or m.end_dim != -1:
                    raise ExportError(f"{name}: only Flatten(1) is supported; got {m}")
                flat = True
            elif kind is nn.Linear:
                if not flat:
                    raise ExportError(f"{name}: put nn.Flatten() before the first Linear layer")
                steps.append(f"linear {name}.weight " + (f"{name}.bias" if m.bias is not None else "-"))
            elif kind in (nn.Dropout, nn.Dropout2d, nn.Identity):
                pass  # no effect at inference time
            else:
                raise ExportError(f"{name}: {kind.__name__} is not supported yet")

    if type(model) is not nn.Sequential:
        raise ExportError(f"expected a plain nn.Sequential, got {type(model).__name__}")
    walk("", model)
    if not steps:
        raise ExportError("the model has no layers")
    if not flat:
        raise ExportError("the model must end with Flatten and Linear layers")
    return ";".join(steps)


def export_sequential(
    model: "torch.nn.Sequential",
    input_shape: tuple[int, int, int],
    path: Union[str, os.PathLike],
    *,
    dtype: "torch.dtype | None" = None,
) -> None:
    """Writes ``model`` to a safetensors file that libhema can run.

    ``input_shape`` is PyTorch's ``(channels, height, width)``. ``dtype`` may be ``torch.float16``
    or ``torch.bfloat16`` for a file half the size; libhema widens it to float32 when loading.
    Raises ``ExportError`` rather than write a file that would give different answers.
    """
    import torch
    from safetensors.torch import save_file

    dtype = dtype or torch.float32
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ExportError(f"dtype must be float32, float16 or bfloat16, not {dtype}")
    graph = _graph(model)
    c, h, w = input_shape
    # clone(): safetensors refuses tensors that share memory, such as tied weights.
    tensors = {
        k: v.detach().to("cpu", dtype).clone().contiguous() for k, v in model.state_dict().items()
    }
    save_file(tensors, os.fspath(path), metadata={"hema.input": f"{h} {w} {c}", "hema.graph": graph})


# ----------------------------------------------------------------------------------- running


def _find_library() -> str:
    if "HEMA_LIB" in os.environ:
        return os.environ["HEMA_LIB"]
    name = {"darwin": "libhema.dylib", "win32": "hema.dll"}.get(sys.platform, "libhema.so")
    here = Path(__file__).resolve().parent
    for folder in (here, here.parents[2] / "build"):
        if (folder / name).is_file():
            return str(folder / name)
    raise FileNotFoundError(f"{name} not found; build it (see README.md) or set HEMA_LIB to its path")


class Library:
    """A loaded libhema. Pass a path, or let it look in ``HEMA_LIB``, this package and build/."""

    def __init__(self, path: Union[str, os.PathLike, None] = None) -> None:
        self._c = c = ct.CDLL(os.fspath(path) if path is not None else _find_library())
        u8p, f32p, u32p = ct.POINTER(ct.c_uint8), ct.POINTER(ct.c_float), ct.POINTER(ct.c_uint32)
        u32, u64, size, i32 = ct.c_uint32, ct.c_uint64, ct.c_size_t, ct.c_int32
        for name, result, args in (
            ("hema_abi_version", u32, []),
            ("hema_model_load", i32, [u8p, size, ct.POINTER(u64)]),
            ("hema_model_shape", i32, [u64, u32p, size]),
            ("hema_model_run", i32, [u64, f32p, size, u32, f32p, size]),
            ("hema_model_free", i32, [u64]),
            ("hema_image_size", i32, [u8p, size, u32p, u32p]),
            ("hema_image_decode_rgba", i32, [u8p, size, u32, u32, u8p, size]),
            ("blood_last_trap_msg", ct.c_char_p, []),
        ):
            fn = getattr(c, name)
            fn.restype, fn.argtypes = result, args
        have = c.hema_abi_version()
        if have >> 16 != ABI_VERSION >> 16 or have & 0xFFFF < ABI_VERSION & 0xFFFF:
            raise RuntimeError(f"libhema has ABI {have:#010x}; this module needs {ABI_VERSION:#010x}")

    def _call(self, name: str, *args) -> None:
        status = getattr(self._c, name)(*args)
        if status == OK:
            return
        if status == 0:
            msg = self._c.blood_last_trap_msg()
            raise HemaError(name, 0, "trapped: " + (msg.decode(errors="replace") if msg else "unknown"))
        raise HemaError(name, status, _ERRORS.get(status, "unknown error"))

    def load(self, source: Union[str, os.PathLike, _BytesLike]) -> "Model":
        """Loads a model from a path or from the bytes of a safetensors file."""
        data = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
        buf = np.frombuffer(data, np.uint8)
        handle = ct.c_uint64()
        self._call("hema_model_load", _u8(buf), buf.size, ct.byref(handle))
        return Model(self, handle.value)

    def image_size(self, data: _BytesLike) -> tuple[int, int]:
        """``(width, height)`` from the file header, without decoding pixels."""
        buf = np.frombuffer(data, np.uint8)
        w, h = ct.c_uint32(), ct.c_uint32()
        self._call("hema_image_size", _u8(buf), buf.size, ct.byref(w), ct.byref(h))
        return w.value, h.value

    def decode_image(self, data: _BytesLike, size: "tuple[int, int] | None" = None) -> np.ndarray:
        """RGBA8 pixels, shape ``(height, width, 4)``. ``size`` is ``(width, height)``."""
        buf = np.frombuffer(data, np.uint8)
        w, h = size or self.image_size(data)
        out = np.empty((h, w, 4), np.uint8)
        self._call("hema_image_decode_rgba", _u8(buf), buf.size, w, h, _u8(out), out.size)
        return out


def _u8(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_uint8))


def _f32(a: np.ndarray):
    return a.ctypes.data_as(ct.POINTER(ct.c_float))


class Model:
    """A network loaded in libhema. Use it as a context manager, or call ``close()``."""

    def __init__(self, lib: Library, handle: int) -> None:
        self._lib, self._handle = lib, handle
        self._lock = threading.Lock()  # libhema refuses a second caller; wait for our turn instead
        dims = (ct.c_uint32 * 6)()
        lib._call("hema_model_shape", handle, dims, 6)
        self.input_shape: tuple[int, int, int] = tuple(dims[:3])
        self.output_shape: tuple[int, int, int] = tuple(dims[3:])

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
            self._lib._call("hema_model_run", self._handle, _f32(x), x.size, len(x), _f32(out), out.size)
        return out

    def close(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, 0
            if handle:
                self._lib._call("hema_model_free", handle)

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # interpreter shutdown, or __init__ failed part-way
            pass
