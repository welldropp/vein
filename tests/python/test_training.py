"""Whole networks trained in Vein, against PyTorch."""
import subprocess

import numpy as np
import pytest
import torch
import torchvision.models as tv
from conftest import blood
from safetensors.torch import load_file, save_file
from test_export import Levels, Mixed, settle
from torch import nn
from vein import export_model


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    path = tmp_path_factory.mktemp("training") / "parity"
    blood("vein.parity.main", "-o", path)
    return lambda *args: subprocess.run([str(path), *map(str, args)], check=True)


def nhwc(x):
    return x.permute(0, 2, 3, 1).contiguous() if x.dim() == 4 else x


def floats(path):
    return torch.from_numpy(np.fromfile(path, np.float32))


def vit():
    model = tv.VisionTransformer(image_size=16, patch_size=8, num_layers=2, num_heads=2, hidden_dim=16, mlp_dim=24, num_classes=5)
    nn.init.normal_(model.heads.head.weight, std=0.1)
    return model


class Net(nn.Module):
    """Convolutions, normalisation, a skip, and a linear layer that reads a picture."""

    def __init__(self, classes=6):
        super().__init__()
        self.a = nn.Conv2d(3, 12, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(12)
        self.b = nn.Conv2d(12, 12, 3, padding=1, groups=3)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(12 * 6 * 6, 24)
        self.head = nn.Linear(24, classes)

    def forward(self, x):
        x = torch.relu(self.bn(self.a(x)))
        x = self.pool(x + torch.nn.functional.silu(self.b(x)))
        return self.head(torch.relu(self.fc(x.flatten(1))))


MODELS = {
    "small": (Net, (3, 12, 12)),
    "every other layer": (Mixed, (3, 16, 12)),
    "group norm and levels": (Levels, (3, 9, 7)),
    "vit": (vit, (3, 16, 16)),
    "resnet18": (lambda: tv.resnet18(num_classes=5), (3, 32, 32)),
    "mobilenet_v3_small": (lambda: tv.mobilenet_v3_small(num_classes=5, dropout=0.0), (3, 32, 32)),
}


@pytest.mark.parametrize("mode", ["step", "still"])
@pytest.mark.parametrize("name", MODELS)
def test_one_step_of_a_whole_network(parity, tmp_path, name, mode):
    """The output, every gradient and the running statistics. The step has size 1, so the change
    of a weight is its gradient."""
    torch.manual_seed(19)
    make, shape = MODELS[name]
    model = make()
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    rates = [m.momentum for m in norms]
    for m in norms:
        m.momentum = None  # settle on the plain average
    settle(model, shape)
    for m, rate in zip(norms, rates):
        m.momentum = rate
    export_model(model, shape, tmp_path / "m")
    # With 4 images the statistics of ResNet-18 are so unstable that PyTorch's own `f32` gradients
    # are off by 1e-4.
    x = torch.randn(16, *shape)
    # PyTorch in `f64`, so that only Vein's rounding counts.
    model.double().train(mode == "step")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    out = model(x.double())
    # Scaled so that the largest gradient is 1, where 1e-5 means something for `f32`.
    mix = torch.randn_like(out)
    grads = torch.autograd.grad((out * mix).sum(), list(model.parameters()), retain_graph=True)
    mix = (mix / max(g.abs().max() for g in grads)).float()
    save_file({"x": nhwc(x), "mix": nhwc(mix)}, tmp_path / "data")
    (out * mix).sum().backward()
    torch.optim.SGD(model.parameters(), 1.0).step()
    parity(mode, tmp_path / "m", tmp_path / "data", tmp_path / "out")
    got, want = load_file(tmp_path / "out"), model.state_dict()
    worst = (floats(tmp_path / "out.values") - nhwc(out).detach().flatten()).abs().max()
    assert worst < 1e-5 * max(1.0, out.abs().max().item())
    moved = 0
    for k, v in want.items():
        if v.is_floating_point():
            assert (got[k] - v).abs().max() < 1e-5, k
            moved += bool((v - before[k]).abs().max() > 1e-4)
    assert moved > 0.6 * len(list(model.parameters()))


@pytest.fixture(scope="module")
def trained(parity, tmp_path_factory):
    """A network PyTorch trained, and a new task for it."""
    folder = tmp_path_factory.mktemp("tuned")
    torch.manual_seed(0)
    model = Net().train()
    x, y = torch.randn(48, 3, 12, 12), torch.arange(48) % 6
    x += torch.randn(6, 3, 1, 1)[y]
    opt = torch.optim.Adam(model.parameters(), 0.01)
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    assert loss < 0.1
    export_model(model.eval(), (3, 12, 12), folder / "m", preprocess="mean 0.5 0.5 0.5;std 0.5 0.5 0.5")
    new = torch.arange(32) % 4
    images = torch.randn(32, 3, 12, 12) + 1.5 * torch.randn(4, 3, 1, 1)[new]
    save_file({"x": nhwc(images), "labels": new.float()}, folder / "data")
    parity("tune", folder / "m", folder / "data", folder / "out")
    return model, images, folder


def test_a_network_fine_tuned_in_vein_loads_in_pytorch(trained):
    model, images, folder = trained
    losses = floats(folder / "out.losses")
    assert losses[0] > 1.0 and losses[-1] < 0.1 * losses[0]
    state = load_file(folder / "out")
    assert not [k for k in state if "lora" in k]
    tuned = Net(classes=4)
    tuned.load_state_dict(state)
    with torch.no_grad():
        want = tuned.eval()(images).flatten()
    assert want.abs().max() > 1
    assert (floats(folder / "out.values") - want).abs().max() < 1e-5 * want.abs().max()
    old = model.state_dict()
    # Adapters changed the frozen matrices; the bias next to one stayed.
    assert (state["fc.weight"] - old["fc.weight"]).abs().max() > 1e-3
    assert torch.equal(state["fc.bias"], old["fc.bias"])
    # A correction of rank 4 at most.
    assert torch.linalg.matrix_rank(state["fc.weight"] - old["fc.weight"], rtol=1e-3) <= 4


def test_a_half_precision_file_loads_in_pytorch(trained):
    _, _, folder = trained
    full, half = load_file(folder / "out"), load_file(folder / "out.half")
    for k, v in full.items():
        if v.dtype == torch.float32:
            assert half[k].dtype == torch.float16 and torch.equal(half[k], v.half()), k
        else:
            assert torch.equal(half[k], v), k


def test_python_runs_every_file_that_training_writes(trained, lib):
    _, images, folder = trained
    want = floats(folder / "out.values").reshape(32, 4)
    pixels = nhwc(images).numpy()
    for name, limit in (("out", 1e-5), ("out.vein", 1e-5), ("out.half", 5e-3)):
        with lib.load(folder / name) as model:
            got = model.run(pixels)
        assert np.abs(np.asarray(got).reshape(32, 4) - want.numpy()).max() < limit * want.abs().max(), name


def test_a_resumed_run_equals_an_uninterrupted_one(trained, parity):
    _, _, folder = trained
    parity("run", folder / "m", folder / "data", folder / "whole", 0, 14)
    parity("run", folder / "m", folder / "data", folder / "part", 0, 5)
    parity("run", folder / "part", folder / "data", folder / "rest", 5, 14)
    whole, rest = (folder / "whole").read_bytes(), (folder / "rest").read_bytes()
    assert whole == rest and whole != (folder / "part").read_bytes()
