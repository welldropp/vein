# SPDX-License-Identifier: MIT
"""Optional CPU inference for LOFOP pipelines with PyTorch installed."""
from __future__ import annotations

import copy
import threading
import tempfile
from pathlib import Path

import torch
from torch import nn

from ..bridge import library
from ..export_fx import export_model


class _RFInput(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.model = source.rf_model.model.model
        for name in ("mean", "std"):
            self.register_buffer(name, torch.as_tensor(getattr(source, name)).reshape(1, 3, 1, 1))

    def forward(self, images):
        return self.model((images - self.mean) / self.std)


def prediction_module(source):
    if isinstance(source, nn.Module):
        return source
    if isinstance(getattr(source, "model", None), nn.Module):
        return source.model
    if callable(getattr(source, "export_module", None)):
        module = source.export_module()
        if isinstance(module, nn.Module):
            return module
    context = getattr(getattr(source, "rf_model", None), "model", None)
    if isinstance(getattr(context, "model", None), nn.Module):
        return _RFInput(source)
    raise TypeError("expected a PyTorch model or LOFOP detector")


class _Conv(nn.Module):
    def __init__(self, layer, owner):
        super().__init__()
        self.source = layer
        self.owner = owner
        self.models = {}

    def forward(self, x):
        if x.ndim != 4 or x.device.type != "cpu" or x.dtype != torch.float32:
            raise ValueError("expected a batch of float32 CPU images")
        shape = tuple(x.shape[1:])
        # Keep partial spatial tiles and multi-panel reductions in the host runtime.
        if x.shape[2] * x.shape[3] < 16 or x.shape[1] > 256:
            return self.source(x)
        if shape not in self.models:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "weights.safetensors"
                export_model(nn.Sequential(self.source), shape, path)
                net = self.owner.lib.load(path, device="edge")
                self.models[shape] = net
                self.owner.models.append(net)
        net = self.models[shape]
        result = net.run(x.permute(0, 2, 3, 1))
        self.owner.calls += 1
        return torch.from_numpy(result.reshape(len(x), *net.output_shape)).permute(0, 3, 1, 2).contiguous()


class Pipeline:
    """Run LOFOP prediction with Vein convolutions and PyTorch for other operations.

    Use as a context manager with fixed input dimensions. The first call prepares
    the model. The original model is unchanged. This mode requires PyTorch.
    """

    def __init__(self, model, shape, lib=None):
        self.lib = lib or library()
        self.shape = tuple(shape)
        self.calls = 0
        self.models = []
        self.lock = threading.Lock()
        self.model = copy.deepcopy(model).cpu().float().eval()
        self.layers = 0
        for parent in list(self.model.modules()):
            for key, child in list(parent.named_children()):
                if (type(child) is nn.Conv2d and child.kernel_size == child.stride == (1, 1) and child.padding_mode == "zeros"
                        and not isinstance(child.padding, str) and not child._forward_hooks
                        and not child._forward_pre_hooks):
                    setattr(parent, key, _Conv(child, self))
                    self.layers += 1
        if not self.layers:
            # Models with patch embeddings or spatial filters and no pointwise layers.
            for parent in list(self.model.modules()):
                for key, child in list(parent.named_children()):
                    if (type(child) is nn.Conv2d and child.in_channels == self.shape[0]
                            and child.groups == 1 and child.padding_mode == "zeros"
                            and not isinstance(child.padding, str)
                            and not child._forward_hooks and not child._forward_pre_hooks):
                        setattr(parent, key, _Conv(child, self))
                        self.layers += 1
        if not self.layers:
            raise ValueError("no compatible convolution layers")

    @torch.inference_mode()
    def predict(self, images):
        """Run a float32 NCHW batch and return the source model's predictions."""
        if not isinstance(images, torch.Tensor):
            images = torch.from_dlpack(images) if hasattr(images, "__dlpack__") else torch.as_tensor(images)
        if (images.ndim != 4 or tuple(images.shape[1:]) != self.shape or not len(images)
                or images.device.type != "cpu" or images.dtype != torch.float32):
            raise ValueError("expected a float32 CPU batch with the configured NCHW dimensions")
        with self.lock:
            if self.model is None:
                raise RuntimeError("pipeline is closed")
            before = self.calls
            result = getattr(self.model, "predict", self.model)(images)
            if before == self.calls:
                raise RuntimeError("no Vein operations were executed")
            return result

    def close(self):
        with self.lock:
            while self.models:
                self.models[-1].close()
                self.models.pop()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
