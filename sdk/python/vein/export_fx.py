# SPDX-License-Identifier: MIT
"""Exports PyTorch models, branches included, to files that Vein runs.

    from vein import export_model

    export_model(torchvision.models.resnet18(weights="DEFAULT"), (3, 224, 224), "resnet18.safetensors")

The model is traced with ``torch.fx`` and each operation is translated. Anything Vein cannot
reproduce raises ``ExportError``; no file is written. Tensors keep PyTorch's names and layout, so
``model.load_state_dict(load_file(path))`` still works.
"""

from __future__ import annotations

import operator
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Union

import torch
import torch.fx
import torch.nn.functional as F
from torch import nn


class ExportError(ValueError):
    """The PyTorch model uses something Vein cannot run yet."""


@dataclass(frozen=True)
class _Value:
    """What step ``at`` produced, and how PyTorch sees it.

    image   (N, C, H, W)
    last    (N, H, W, C)
    tokens  (N, T, C)
    turned  (N, C, H*W): an image flattened from dimension 2, waiting to become tokens
    flat    (N, C*H*W): an image flattened from dimension 1
    vector  (N, C)
    """

    at: int
    kind: str


@dataclass(frozen=True)
class _Stored:
    """A parameter or buffer, possibly repeated along the batch."""

    name: str
    shape: tuple


class _Run(torch.fx.Interpreter):
    """Runs the traced model once and keeps every intermediate value."""

    def __init__(self, gm):
        super().__init__(gm, garbage_collect_values=False)
        self.seen: dict = {}

    def run_node(self, n):
        out = super().run_node(n)
        # Shapes only: an in-place operation may change the tensor later.
        self.seen[n] = tuple(out.shape) if isinstance(out, torch.Tensor) else out
        return out


def _leaves(v) -> list:
    """The values in nested lists, tuples and dictionaries, in order."""
    if isinstance(v, dict):
        v = list(v.values())
    return [x for part in v for x in _leaves(part)] if isinstance(v, (list, tuple)) else [v]


def _pair(v) -> tuple:
    return tuple(v) if isinstance(v, (tuple, list, torch.Size)) else (v, v)


def _two(v) -> str:
    a, b = _pair(v)
    return f"{a}" if a == b else f"{a},{b}"


_ACTIVATIONS = {
    nn.ReLU: "relu", nn.ReLU6: "relu6", nn.SiLU: "silu", nn.Sigmoid: "sigmoid", nn.Tanh: "tanh",
    nn.Hardswish: "hardswish", nn.Hardsigmoid: "hardsigmoid",
    F.relu: "relu", torch.relu: "relu", F.relu6: "relu6", F.silu: "silu", torch.sigmoid: "sigmoid",
    F.sigmoid: "sigmoid", torch.tanh: "tanh", F.hardswish: "hardswish", F.hardsigmoid: "hardsigmoid",
    "relu": "relu", "sigmoid": "sigmoid", "tanh": "tanh", "relu_": "relu",
}
_NOTHING = (nn.Identity, nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


class _Writer:
    def __init__(self, gm, seen: dict, batch: int) -> None:
        self.gm, self.seen, self.batch = gm, seen, batch
        self.steps: list[str] = []
        self.values: dict = {}
        self.modules = dict(gm.named_modules())
        self.stored = {**dict(gm.named_parameters(remove_duplicate=False)), **dict(gm.named_buffers(remove_duplicate=False))}

    # -- helpers

    def fail(self, node, why: str):
        what = node.target if isinstance(node.target, str) else getattr(node.target, "__name__", node.target)
        raise ExportError(f"{node.name} ({what}): {why}")

    def add(self, text: str, *reads: _Value, kind: str) -> _Value:
        if [r.at for r in reads] != [len(self.steps)]:
            text += "".join(f" @{r.at}" for r in reads)
        self.steps.append(text)
        return _Value(len(self.steps), kind)

    def concrete(self, a) -> Any:
        """An argument with every non-tensor node replaced by its value."""
        return torch.fx.node.map_arg(a, lambda n: n if n in self.values else self.seen[n])

    def tensor(self, node, a) -> _Value:
        v = self.values.get(a) if isinstance(a, torch.fx.Node) else None
        if not isinstance(v, _Value):
            self.fail(node, "expected the result of an earlier layer here")
        return v

    def names(self, prefix: str, *parts: str) -> str:
        return " ".join(f"{prefix}.{p}" if self.stored.get(f"{prefix}.{p}") is not None else "-" for p in parts)

    # -- translation

    def run(self) -> str:
        output = None
        for node in self.gm.graph.nodes:
            if node.op == "placeholder":
                self.values[node] = _Value(0, "image")
            elif node.op == "output":
                output = self.concrete(node.args[0])
                last = node
            elif node.op == "get_attr":
                self.values[node] = _Stored(node.target, self.seen[node])
            elif not any(n in self.values for n in node.all_input_nodes):
                continue  # arithmetic on sizes
            else:
                out = getattr(self, node.op)(node)
                if out is not None:
                    self.values[node] = out
                    self.in_place(node, out)
        outs = []
        for o in _leaves(output):
            v = self.tensor(last, o)
            if v.kind in ("flat", "turned"):
                self.fail(last, "an output is a flattened image; return the image itself")
            if v.at == 0 or v.at in outs:
                self.fail(last, "an output is the input itself, or is returned twice")
            outs.append(v.at)
        if not outs:
            self.fail(last, "the model returns nothing")
        self.outputs = "" if outs == [len(self.steps)] else " ".join(f"@{at}" for at in outs)
        return ";".join(self.steps)

    def in_place(self, node, out) -> None:
        """After ``relu_(x)``, later readers of ``x`` see the new value."""
        m = self.modules.get(node.target) if node.op == "call_module" else None
        changed = getattr(m, "inplace", False) or node.kwargs.get("inplace") or (
            node.op == "call_method" and node.target.endswith("_")) or node.target in (operator.iadd, operator.imul)
        if changed and isinstance(node.args[0], torch.fx.Node):
            self.values[node.args[0]] = out

    def activation(self, node, name: str) -> _Value:
        x = self.tensor(node, node.args[0])
        return self.add(name, x, kind=x.kind)

    def call_module(self, node):
        m, name = self.modules[node.target], node.target
        # Exact types: a subclass may override forward(), and exporting it would be a guess.
        t = type(m)
        x = self.tensor(node, node.args[0])
        if t in _NOTHING or t.__name__ == "StochasticDepth":
            return x
        if t in _ACTIVATIONS:
            return self.activation(node, _ACTIVATIONS[t])
        if t is nn.GELU:
            return self.activation(node, "gelutanh" if m.approximate == "tanh" else "gelu")
        if t is nn.Conv2d:
            if x.kind != "image" or m.padding_mode != "zeros":
                self.fail(node, "needs an image and zero padding")
            pad = m.padding
            if pad == "valid":
                pad = 0
            elif pad == "same":
                full = [d * (k - 1) for d, k in zip(m.dilation, m.kernel_size)]
                if any(f % 2 for f in full):
                    self.fail(node, "'same' padding is uneven for this kernel")
                pad = [f // 2 for f in full]
            text = f"conv2d {self.names(name, 'weight', 'bias')} s={_two(m.stride)} p={_two(pad)}"
            text += f" d={_two(m.dilation)}" if _pair(m.dilation) != (1, 1) else ""
            text += f" g={m.groups}" if m.groups != 1 else ""
            return self.add(text, x, kind="image")
        if t is nn.BatchNorm2d:
            if x.kind != "image" or m.running_mean is None:
                self.fail(node, "needs an image and running statistics")
            # Only training needs it. None, a plain average over all batches, has no counterpart.
            rate = "" if m.momentum in (None, 0.1) else f" momentum={m.momentum:g}"
            return self.add(f"batchnorm {self.names(name, 'weight', 'bias', 'running_mean', 'running_var')} eps={m.eps:g}{rate}", x, kind="image")
        if t is nn.LayerNorm:
            width = self.seen[node][-1]
            if x.kind not in ("tokens", "last", "vector") or tuple(m.normalized_shape) != (width,):
                self.fail(node, "normalises more than the channels")
            return self.add(f"layernorm {self.names(name, 'weight', 'bias')} eps={m.eps:g}", x, kind=x.kind)
        if t is nn.GroupNorm:
            if x.kind != "image":
                self.fail(node, "needs an image")
            return self.add(f"groupnorm {self.names(name, 'weight', 'bias')} g={m.num_groups} eps={m.eps:g}", x, kind="image")
        if t is nn.RMSNorm:
            width = self.seen[node][-1]
            if x.kind not in ("tokens", "last", "vector") or tuple(m.normalized_shape) != (width,):
                self.fail(node, "normalises more than the channels")
            eps = m.eps if m.eps is not None else torch.finfo(torch.float32).eps
            return self.add(f"rmsnorm {self.names(name, 'weight')} eps={eps:.9g}", x, kind=x.kind)
        if t is nn.Linear:
            if x.kind in ("image", "turned"):
                self.fail(node, "applies to image columns; flatten first")
            text = self.names(name, "weight", "bias")
            if x.kind in ("flat", "vector"):
                return self.add(f"linear {text}", x, kind="vector")
            return self.add(f"dense {text}", x, kind=x.kind)
        if t is nn.MaxPool2d:
            return self.max_pool(node, x, m.kernel_size, m.stride, m.padding, m.dilation, m.ceil_mode, m.return_indices)
        if t is nn.AvgPool2d:
            return self.avg_pool(node, x, m.kernel_size, m.stride, m.padding, m.ceil_mode, m.count_include_pad, m.divisor_override)
        if t is nn.AdaptiveAvgPool2d:
            return self.adaptive(node, x)
        if t is nn.Flatten:
            return self.reshape(node, x)
        if t is nn.Upsample:
            return self.resize(node, x, m.mode, m.align_corners)
        if t is nn.Softmax:
            return self.softmax(node, x, m.dim)
        if t is nn.MultiheadAttention:
            return self.attention(node, m)
        self.fail(node, f"{t.__name__} is not supported yet")

    def call_function(self, node):
        f = node.target
        args, kw = self.concrete(node.args), self.concrete(node.kwargs)
        if f in _ACTIVATIONS:
            return self.activation(node, _ACTIVATIONS[f])
        if f is F.gelu:
            return self.activation(node, "gelutanh" if kw.get("approximate") == "tanh" else "gelu")
        if f in (operator.add, operator.iadd, torch.add):
            if kw.get("alpha", 1) != 1:
                self.fail(node, "alpha is not supported")
            return self.plus(node, args[0], args[1])
        if f in (operator.mul, operator.imul, torch.mul):
            return self.times(node, args[0], args[1])
        if f in (torch.cat, torch.concat):
            return self.concat(node, args[0], args[1] if len(args) > 1 else kw.get("dim", 0))
        if f is operator.getitem:
            return self.item(node, args[0], args[1])
        if f is getattr or f is torch._assert:
            return None
        x = self.tensor(node, args[0])
        if f in (torch.flatten, torch.reshape, torch.permute, torch.transpose):
            return self.reshape(node, x)
        if f is torch.mean:
            return self.mean(node, x)
        if f is F.adaptive_avg_pool2d:
            return self.adaptive(node, x)
        get = lambda i, key, default: args[i] if len(args) > i else kw.get(key, default)  # noqa: E731
        if f is F.avg_pool2d:
            k = get(1, "kernel_size", None)
            return self.avg_pool(node, x, k, get(2, "stride", None) or k, get(3, "padding", 0), get(4, "ceil_mode", False),
                                 get(5, "count_include_pad", True), get(6, "divisor_override", None))
        if getattr(f, "__name__", "") == "max_pool2d":
            k = get(1, "kernel_size", None)
            return self.max_pool(node, x, k, get(2, "stride", None) or k, get(3, "padding", 0), get(4, "dilation", 1),
                                 get(5, "ceil_mode", False), kw.get("return_indices", False))
        if f is F.interpolate:
            return self.resize(node, x, kw.get("mode", args[3] if len(args) > 3 else "nearest"), kw.get("align_corners"))
        if f in (torch.softmax, F.softmax):
            return self.softmax(node, x, kw.get("dim", args[1] if len(args) > 1 else None))
        if f is F.dropout or getattr(f, "__name__", "") == "stochastic_depth":
            where = 2 if f is F.dropout else 3
            if kw.get("training", args[where] if len(args) > where else True):
                self.fail(node, "is in training mode; pass training=self.training")
            return x
        self.fail(node, "not supported yet")

    def call_method(self, node):
        name = node.target
        args, kw = self.concrete(node.args), self.concrete(node.kwargs)
        a = self.values.get(node.args[0])
        if name in ("dim", "size"):
            return None
        if isinstance(a, _Stored):
            shape = self.seen[node]
            tail = lambda s: tuple(s[1:]) if len(s) == 3 else tuple(s)  # noqa: E731
            if name in ("expand", "repeat") and tail(shape) == tail(a.shape):
                return a
            self.fail(node, "only expand() along the batch works on a stored tensor")
        if name in _ACTIVATIONS:
            return self.activation(node, _ACTIVATIONS[name])
        if name in ("add", "add_"):
            return self.plus(node, args[0], args[1])
        if name in ("mul", "mul_"):
            return self.times(node, args[0], args[1])
        x = self.tensor(node, args[0])
        if name in ("flatten", "view", "reshape", "permute", "transpose", "squeeze", "unsqueeze"):
            return self.reshape(node, x)
        if name in ("contiguous", "clone"):
            return x
        if name == "mean":
            return self.mean(node, x)
        if name == "softmax":
            return self.softmax(node, x, args[1] if len(args) > 1 else kw.get("dim"))
        self.fail(node, "not supported yet")

    # -- operations

    def plus(self, node, a, b) -> _Value:
        a, b = (self.values.get(v) if isinstance(v, torch.fx.Node) else v for v in (a, b))
        if isinstance(a, _Stored):
            a, b = b, a
        if isinstance(a, _Value) and isinstance(b, _Stored):
            want = self.seen[node]
            if a.kind != "tokens" or tuple(b.shape[-2:]) != tuple(want[1:]) or (len(b.shape) == 3 and b.shape[0] != 1):
                self.fail(node, "a stored tensor can only be added to tokens, with the same shape")
            return self.add(f"addparam {b.name}", a, kind="tokens")
        if not (isinstance(a, _Value) and isinstance(b, _Value)):
            self.fail(node, "adding a constant is not supported")
        shapes = [self.seen[n] for n in node.args[:2]]
        if a.kind != b.kind or shapes[0] != shapes[1]:
            self.fail(node, f"broadcasting {shapes[0]} with {shapes[1]} is not supported")
        return self.add("add", a, b, kind=a.kind)

    def times(self, node, a, b) -> _Value:
        x, y = self.tensor(node, a), self.tensor(node, b)
        sx, sy = self.seen[a], self.seen[b]
        if sx != sy and sx[2:] == (1, 1):
            x, y, sx, sy = y, x, sy, sx
        if x.kind != y.kind or (sx != sy and not (x.kind == "image" and sy == (*sx[:2], 1, 1))):
            self.fail(node, f"broadcasting {sx} with {sy} is not supported")
        return self.add("mul", x, y, kind=x.kind)

    def concat(self, node, parts, dim) -> _Value:
        rank = len(self.seen[node])
        dim %= rank
        found = [self.values.get(p) for p in parts]
        if len(found) == 2 and isinstance(found[0], _Stored) and isinstance(found[1], _Value) and found[1].kind == "tokens" and dim == 1:
            return self.add(f"prepend {found[0].name}", found[1], kind="tokens")
        vs = [self.tensor(node, p) for p in parts]
        kind = vs[0].kind
        if len(vs) > 1 and dim == 1 and all(v.kind == "tokens" for v in vs):
            return self.add("join", *vs, kind="tokens")
        if any(v.kind != kind for v in vs) or {"image": 1, "last": 3, "tokens": 2, "vector": 1}.get(kind) != dim:
            self.fail(node, "only channels, or rows of tokens, can be concatenated")
        return vs[0] if len(vs) == 1 else self.add("concat", *vs, kind=kind)

    def item(self, node, a, index):
        v = self.values.get(a)
        if v is None:
            return None
        if a.op == "call_module" and type(self.modules[a.target]) is nn.MultiheadAttention:
            return v if index == 0 else None  # the weights: refused only if something reads them
        if isinstance(v, _Value) and v.kind == "tokens" and isinstance(index, tuple) and len(index) == 2:
            if index[0] == slice(None) and isinstance(index[1], int):
                return self.add(f"take i={index[1] % self.seen[a][1]}", v, kind="vector")
        self.fail(node, "only x[:, i] on tokens is supported")

    def reshape(self, node, x: _Value) -> _Value:
        before, after = self.seen[node.args[0]], self.seen[node]
        moves = node.target in ("permute", "transpose", torch.permute, torch.transpose)
        if before == after and not moves:
            return x
        if moves:
            probe = torch.arange(len(before)).tolist()
            dims = self.concrete(node.args[1:]) or tuple(self.concrete(node.kwargs).values())
            if node.target in ("transpose", torch.transpose):
                i, j = dims
                probe[i], probe[j] = probe[j], probe[i]
            else:
                dims = dims[0] if isinstance(dims[0], (tuple, list)) else dims
                probe = [d % len(before) for d in dims]
            if x.kind == "turned" and probe == [0, 2, 1]:
                return self.add("tokens", x, kind="tokens")
            if x.kind == "image" and probe == [0, 2, 3, 1]:
                return _Value(x.at, "last")
            if x.kind == "last" and probe == [0, 3, 1, 2]:
                return _Value(x.at, "image")
            self.fail(node, f"reordering {x.kind} dimensions as {probe} is not supported")
        if after[0] != self.batch:
            self.fail(node, "mixes images of the batch")
        if x.kind in ("image", "flat") and len(after) == 2:
            pixels = before[2] * before[3] if x.kind == "image" else 0
            return _Value(x.at, "vector" if pixels == 1 else "flat")
        if x.kind == "image" and after == (*before[:2], before[2] * before[3]):
            return _Value(x.at, "turned")
        if x.kind == "last" and after == (before[0], before[1] * before[2], before[3]):
            return self.add("tokens", x, kind="tokens")
        if x.kind == "vector" and after == (*before, 1, 1):
            return _Value(x.at, "image")
        if x.kind == "tokens" and after == (before[0], before[2]) and before[1] == 1:
            return _Value(x.at, "vector")
        self.fail(node, f"reshaping {x.kind} {before} to {after} is not supported")

    def mean(self, node, x: _Value) -> _Value:
        before, after = self.seen[node.args[0]], self.seen[node]
        rest = self.concrete(node.args[1:])
        dim = self.concrete(node.kwargs).get("dim", rest[0] if rest else None)
        dims = sorted(d % len(before) for d in ((dim,) if isinstance(dim, int) else dim or ()))
        if (x.kind, dims) not in [("image", [2, 3]), ("last", [1, 2]), ("tokens", [1])]:
            self.fail(node, "only averages over all positions are supported")
        out = self.add("adaptiveavg o=1", x, kind="vector")
        return _Value(out.at, x.kind) if len(after) == len(before) else out

    def adaptive(self, node, x: _Value) -> _Value:
        if x.kind != "image":
            self.fail(node, "needs an image")
        return self.add(f"adaptiveavg o={_two(self.seen[node][2:])}", x, kind="image")

    def whole(self, node, k, stride, pad, dilation=1) -> bool:
        """Whether ceil_mode made no difference for this input size."""
        before, after = self.seen[node.args[0]], self.seen[node]
        return all(
            (n + 2 * p - d * (w - 1) - 1) // s + 1 == m
            for n, m, w, s, p, d in zip(before[2:], after[2:], _pair(k), _pair(stride), _pair(pad), _pair(dilation)))

    def max_pool(self, node, x, k, stride, pad, dilation, ceil, indices) -> _Value:
        if x.kind != "image" or indices or (ceil and not self.whole(node, k, stride, pad, dilation)):
            self.fail(node, "needs an image, whole windows and no return_indices")
        text = f"maxpool k={_two(k)} s={_two(stride)} p={_two(pad)}"
        return self.add(text + (f" d={_two(dilation)}" if _pair(dilation) != (1, 1) else ""), x, kind="image")

    def avg_pool(self, node, x, k, stride, pad, ceil, count_pad, divisor) -> _Value:
        if x.kind != "image" or divisor or (ceil and not self.whole(node, k, stride, pad)):
            self.fail(node, "needs an image, whole windows and no divisor_override")
        return self.add(f"avgpool k={_two(k)} s={_two(stride)} p={_two(pad)} pad={int(count_pad)}", x, kind="image")

    def resize(self, node, x, mode, align) -> _Value:
        before, after = self.seen[node.args[0]], self.seen[node]
        by = after[-1] // before[-1]
        if x.kind != "image" or mode not in ("nearest", "bilinear") or align or after[2:] != (before[2] * by, before[3] * by):
            self.fail(node, "only whole-number nearest or bilinear upsampling with align_corners=False is supported")
        return self.add(f"upsample by={by} smooth={int(mode == 'bilinear')}", x, kind="image")

    def softmax(self, node, x, dim) -> _Value:
        rank = len(self.seen[node])
        if dim is None or {"image": 1, "last": 3, "tokens": 2, "vector": 1}.get(x.kind) != dim % rank:
            self.fail(node, "only softmax over channels is supported")
        return self.add("softmax", x, kind=x.kind)

    def attention(self, node, m) -> _Value:
        q, k, v = ([*node.args, None, None, None][:3])
        q, k, v = (node.kwargs.get(n, a) for n, a in zip(("query", "key", "value"), (q, k, v)))
        extra = {n: a for n, a in node.kwargs.items() if n not in ("query", "key", "value", "need_weights", "average_attn_weights")}
        x = self.tensor(node, q)
        if not (q is k is v) or any(a not in (None, False) for a in extra.values()) or len(node.args) > 3:
            self.fail(node, "only self-attention without masks is supported")
        if x.kind != "tokens" or not m.batch_first or m.bias_k is not None or m.add_zero_attn or m.in_proj_weight is None:
            self.fail(node, "needs batch_first=True, equal sizes and no added key")
        n = node.target
        return self.add(f"attention {self.names(n, 'in_proj_weight', 'in_proj_bias', 'out_proj.weight', 'out_proj.bias')} heads={m.num_heads}", x, kind="tokens")


def trace(model: nn.Module, input_shape: tuple[int, int, int]) -> "tuple[str, str]":
    """The ``vein.graph`` and ``vein.outputs`` texts for a model in evaluation mode."""
    batch = 3  # an unusual size, so a reshape that mixes images is noticed
    try:
        gm = torch.fx.symbolic_trace(model)
    except Exception as e:
        raise ExportError(f"torch.fx cannot trace this model: {e}") from e
    if sum(n.op == "placeholder" for n in gm.graph.nodes) != 1:
        raise ExportError("the model must take exactly one image tensor")
    first = next((p for p in model.parameters()), torch.zeros(1))
    run = _Run(gm)
    with torch.no_grad():
        run.run(torch.zeros(batch, *input_shape, dtype=first.dtype, device=first.device))
    writer = _Writer(gm, run.seen, batch)
    return writer.run(), writer.outputs


def export_model(
    model: nn.Module,
    input_shape: tuple[int, int, int],
    path: Union[str, os.PathLike],
    *,
    dtype: "torch.dtype | None" = None,
    preprocess: "str | None" = None,
    postprocess: "str | None" = None,
    labels: "list[str] | None" = None,
) -> None:
    """Writes ``model`` to a safetensors file that Vein can run.

    ``input_shape`` is PyTorch's ``(channels, height, width)``. ``dtype`` may be ``torch.float16``
    or ``torch.bfloat16`` for a file half the size; Vein widens it to float32 when loading.
    ``preprocess`` holds the steps that turn a picture into the input, such as
    ``"resize 256;crop 224 224;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"``; ``Model.prepare``
    runs them. ``postprocess`` says what the outputs mean, such as ``"classify"``, for
    ``Model.predict``. docs/FORMAT.md lists both. ``labels`` are the names of the classes. A model
    may return several tensors, in tuples, lists or dictionaries.
    """
    from safetensors.torch import save_file

    dtype = dtype or torch.float32
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ExportError(f"dtype must be float32, float16 or bfloat16, not {dtype}")
    was_training = model.training
    model.eval()
    try:
        graph, outputs = trace(model, input_shape)
    finally:
        model.train(was_training)
    c, h, w = input_shape
    # clone(): safetensors refuses tensors that share memory, such as tied weights.
    tensors = {
        k: v.detach().to("cpu", dtype if v.is_floating_point() else v.dtype).clone().contiguous()
        for k, v in model.state_dict().items()
    }
    metadata = {"vein.input": f"{h} {w} {c}", "vein.graph": graph}
    if preprocess is not None:
        metadata["vein.pre"] = preprocess
    if outputs:
        metadata["vein.outputs"] = outputs
    if postprocess is not None:
        metadata["vein.post"] = postprocess
    if labels is not None:
        if any("\n" in name for name in labels):
            raise ExportError("a label may not contain a line break")
        metadata["vein.labels"] = "\n".join(labels)
    save_file(tensors, os.fspath(path), metadata=metadata)


def export(model: nn.Module, input_shape: tuple[int, int, int], path: Union[str, os.PathLike],
           kind: "str | None" = None, **notes) -> None:
    """``export_model`` for any kind of file: f32, f16, onnx, gguf or vein. Without ``kind``, the
    ending of ``path`` decides. ``notes`` are the other arguments of ``export_model``."""
    from .train import convert

    with tempfile.TemporaryDirectory() as folder:
        plain = os.path.join(folder, "model.safetensors")
        export_model(model, input_shape, plain, **notes)
        convert(plain, path, kind)
