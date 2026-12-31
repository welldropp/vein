"""Exported models must match PyTorch, on both engines; what can't match must be refused."""
import ctypes as ct
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchvision.models as tv
from conftest import blood
from safetensors.torch import load_file
from torch import nn
from vein import ExportError, export_model

U8, F32 = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.uint8, np.float32))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("probe") / ("p.dylib" if sys.platform == "darwin" else "p.so")
    blood("probe", "--emit", "cdylib", "-o", path)
    f = ct.CDLL(str(path)).probe_engine_ns
    f.argtypes = [U8, ct.c_size_t, F32, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_uint32, F32, ct.c_size_t]
    f.restype = ct.c_uint64
    return f


def settle(model, shape):
    """Gives batch normalisation real statistics, as training would."""
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(8, *shape))
    return model.eval()


def differences(engine, model, shape, path, n=3, **kw):
    """Largest difference from PyTorch on each engine, relative to the largest output."""
    export_model(model, shape, path, **kw)
    x = torch.randn(n, *shape)
    with torch.no_grad():
        want = model(x)
    want = (want.permute(0, 2, 3, 1) if want.dim() == 4 else want).reshape(n, -1).numpy()
    file, nhwc = np.fromfile(path, np.uint8), x.permute(0, 2, 3, 1).contiguous().numpy()
    assert np.ptp(want) > 0  # a constant output would pass for the wrong reason
    result = []
    for which in (0, 1):
        out = np.full(want.shape, np.nan, np.float32)
        assert engine(file, file.size, nhwc, nhwc.size, n, which, 2, out, out.size) > 0
        result.append(np.abs(out - want).max() / np.abs(want).max())
    return result


@pytest.mark.parametrize("name", ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_small", "vgg11_bn", "squeezenet1_1", "densenet121"])
def test_torchvision_cnns(engine, tmp_path, name):
    torch.manual_seed(0)
    model = settle(getattr(tv, name)(num_classes=20), (3, 64, 64))
    assert max(differences(engine, model, (3, 64, 64), tmp_path / "m")) < 1e-4
    fresh = getattr(tv, name)(num_classes=20)
    fresh.load_state_dict(load_file(tmp_path / "m"))  # the file is still an ordinary checkpoint


def test_torchvision_vit(engine, tmp_path):
    torch.manual_seed(0)
    model = tv.VisionTransformer(image_size=32, patch_size=8, num_layers=2, num_heads=4, hidden_dim=48, mlp_dim=96, num_classes=20)
    nn.init.normal_(model.heads.head.weight)
    assert max(differences(engine, model.eval(), (3, 32, 32), tmp_path / "m")) < 1e-4


class Mixed(nn.Module):
    """Operations the torchvision models don't use."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 12, (3, 5), stride=(2, 1), padding=(1, 2), groups=3)
        self.b = nn.Conv2d(12, 12, 3, padding=2, dilation=2, groups=2)
        self.norm = nn.RMSNorm(12)
        self.free = nn.BatchNorm2d(12, affine=False)
        self.act = nn.ModuleList([nn.GELU(), nn.GELU("tanh"), nn.SiLU(), nn.Sigmoid(), nn.Tanh(), nn.Hardsigmoid(), nn.Hardswish()])
        self.end = nn.Conv2d(36, 4, 1, bias=False)

    def forward(self, x):
        x = self.b(self.a(x))
        y = self.free(x)
        for f in self.act:
            y = f(y) + x
        z = self.norm(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        small = F.max_pool2d(z, 2)
        up = F.interpolate(small, scale_factor=2, mode="bilinear", align_corners=False)
        near = F.interpolate(F.avg_pool2d(z, 2), scale_factor=2)
        return torch.softmax(self.end(torch.cat([up, near, z], 1)), 1)


def test_other_operations(engine, tmp_path):
    torch.manual_seed(1)
    model = settle(Mixed(), (3, 16, 12))
    assert max(differences(engine, model, (3, 16, 12), tmp_path / "m")) < 1e-4


class Levels(nn.Module):
    """Group normalisation, and one head on two scales, as detectors have."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 12, 3, padding=1)
        self.first = nn.GroupNorm(4, 12)
        # Not one channel per group: after a ReLU a whole channel can be constant, and dividing by
        # its spread of 0 multiplies the rounding, in PyTorch's `f32` as well.
        self.plain = nn.GroupNorm(3, 12, affine=False)
        self.whole = nn.GroupNorm(1, 12, eps=1e-3)
        self.down = nn.Conv2d(12, 12, 3, stride=2, padding=1)
        self.head = nn.Conv2d(12, 5, 1)
        for m in (self.first, self.whole):
            nn.init.normal_(m.weight, 1.0, 0.3)
            nn.init.normal_(m.bias)

    def forward(self, x):
        x = self.plain(torch.relu(self.first(self.a(x))))
        y = torch.relu(self.whole(self.down(x)))
        return torch.cat([self.head(v).flatten(2).transpose(1, 2) for v in (x, y, x)], 1)


def test_group_norm_and_joined_levels(engine, tmp_path):
    torch.manual_seed(4)
    assert max(differences(engine, Levels().eval(), (3, 9, 7), tmp_path / "m")) < 1e-5


class InPlace(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(2, 4, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.c(x)
        z = self.relu(y)
        return y + z  # y was changed by the line above


def test_in_place_changes_are_followed(engine, tmp_path):
    torch.manual_seed(2)
    assert max(differences(engine, InPlace().eval(), (2, 9, 7), tmp_path / "m")) < 1e-5


class Doubled(nn.ReLU):
    def forward(self, x):
        return super().forward(x) * 2


@pytest.mark.parametrize("model", [nn.Sequential(nn.Linear(4, 4)), nn.Sequential(Doubled()), nn.Sequential()])
def test_refused_models(tmp_path, model):
    with pytest.raises(ExportError):
        export_model(model, (1, 4, 4), tmp_path / "m")


class Fn(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f, self.c = f, nn.Conv2d(3, 4, 3, padding=1)

    def forward(self, x):
        return self.f(self.c(x))


@pytest.mark.parametrize("f", [
    lambda x: x + 1, lambda x: x * 2, lambda x: x.flatten(1), lambda x: x[:, :2], lambda x: x.sum(1),
    lambda x: x.reshape(-1, 8, 8), lambda x: torch.softmax(x, 2), lambda x: F.max_pool2d(x, 3, 2, ceil_mode=True),
    lambda x: F.interpolate(x, size=(12, 12)), lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True),
    lambda x: F.dropout(x, 0.5), lambda x: x.mean(1), lambda x: (x, x), lambda x: x.permute(0, 1, 3, 2), lambda x: torch.cat([x, x], 2),
    lambda x: F.group_norm(x, 2),
])
def test_refusals(tmp_path, f):
    with pytest.raises(ExportError):
        export_model(Fn(f), (3, 8, 8), tmp_path / "m")
    assert not (tmp_path / "m").exists()


def test_mutated_graphs_never_trap(lib, tmp_path):
    """Random edits to a valid graph must be refused or run; a status of 0 would mean a trap."""
    import json
    import random

    from vein import VeinError

    torch.manual_seed(3)
    vit = tv.VisionTransformer(image_size=16, patch_size=8, num_layers=1, num_heads=2, hidden_dim=12, mlp_dim=16, num_classes=5)
    rng = random.Random(0)
    ran = refused = 0
    for model, shape in [(Mixed().eval(), (3, 16, 12)), (Levels().eval(), (3, 9, 7)), (vit.eval(), (3, 16, 16))]:
        export_model(model, shape, tmp_path / "m")
        data = (tmp_path / "m").read_bytes()
        n = int.from_bytes(data[:8], "little")
        header, body = json.loads(data[8 : 8 + n]), data[8 + n :]
        graph = header["__metadata__"]["vein.graph"]
        words = sorted(set(graph.replace(";", " ").split())) + ["@0", "@99", "-", "p=65536", "s=0", "k=0", "k=9,1", "by=64", "heads=5",
                 "g=3", "d=70000", "o=0", "o=9000", "i=4", "eps=nan", "s=18446744073709551615", "upsample", "tokens", "concat @0 @0", "join @0 @0", "g=0", "g=65537"]
        for _ in range(1500):
            steps = [s.split() for s in graph.split(";")]
            for _ in range(rng.choice([1, 1, 2, 3])):
                s = rng.choice(steps)
                what = rng.random()
                if what < 0.5:
                    s[rng.randrange(len(s))] = rng.choice(words)
                elif what < 0.7:
                    s.append(rng.choice(words))
                elif what < 0.85 and len(steps) > 1:
                    steps.remove(s)
                else:
                    steps.insert(rng.randrange(len(steps)), list(rng.choice(steps)))
            header["__metadata__"]["vein.graph"] = ";".join(map(" ".join, steps))
            text = json.dumps(header).encode()
            try:
                with lib.load(len(text).to_bytes(8, "little") + text + body) as net:
                    if np.prod(net.output_shape) < 1e6:
                        net.run(np.ones((2, *net.input_shape), np.float32))
                ran += 1
            except VeinError as e:
                assert e.status < 0, f"{e}: {header['__metadata__']['vein.graph']}"
                refused += 1
    assert ran > 100 and refused > 100
