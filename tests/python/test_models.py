"""The networks of `vein.models` against torchvision, whose code was not used to write them."""
import copy
import subprocess

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torchvision.models as tv
from conftest import blood
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from test_training import floats, nhwc
from torch import nn
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.fcos import FCOS
from torchvision.ops.feature_pyramid_network import LastLevelP6P7
from torchvision.models.convnext import CNBlock
from vein import export_model

# One size for all. Only ResNet-50 and the transformer are slow, so they get fewer pictures.
CLASSIFIERS = {"resnet18": 8, "resnet50": 4, "mobilenet_v2": 8, "mobilenet_v3_small": 8, "mobilenet_v3_large": 8, "vit_b_16": 2}
SIDE = 64


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "parity"
    blood("vein.parity.main", "-o", path)
    return lambda *args: subprocess.run([str(path), *map(str, args)], check=True)


def torchvision_model(name, classes):
    if name == "vit_b_16":
        return tv.vit_b_16(image_size=SIDE, num_classes=classes)
    model = getattr(tv, name)(num_classes=classes)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    return model


def about(path):
    with safe_open(path, "pt") as f:
        return f.metadata()


def pictures(n):
    """Smooth, as photographs are. On noise some channels hardly vary, and dividing by their spread
    makes PyTorch's own `f32` differ from its `f64` in the second digit of the loss."""
    return nn.functional.interpolate(torch.randn(n, 3, SIDE // 8, SIDE // 8), size=(SIDE, SIDE), mode="bilinear") * 1.5


def warm_up(model, steps=20):
    """The same effect comes from fresh weights, so both sides start after a little training."""
    model.train()
    o = torch.optim.SGD(model.parameters(), 0.01, momentum=0.9)
    for _ in range(steps):
        o.zero_grad()
        nn.functional.cross_entropy(model(pictures(16)), torch.randint(0, 7, (16,))).backward()
        o.step()


def one_step(model, x, labels, rate):
    """The loss before and after a step."""
    model.train()
    model.zero_grad()
    before = nn.functional.cross_entropy(model(x), labels)
    before.backward()
    torch.optim.SGD(model.parameters(), rate).step()
    return before.item(), nn.functional.cross_entropy(model(x), labels).item()


def weights(model):
    return {k: v.contiguous() for k, v in model.state_dict().items() if "num_batches" not in k}


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_the_same_network_as_torchvision(parity, tmp_path, name):
    torch.manual_seed(3)
    parity("model", name, 7, SIDE, SIDE, tmp_path / "m")
    start = load_file(tmp_path / "m")
    model = torchvision_model(name, 7)
    # Every tensor starts as torchvision's does: the same constant, or as widely spread.
    assert set(start) == set(weights(model))
    for k, v in weights(model).items():
        got = start[k]
        assert got.shape == v.shape, k
        if v.numel() == 1 or v.std() == 0:
            assert torch.equal(got, v), k
        elif v.numel() > 100 and not k.endswith("bias"):
            assert abs(got.std() - v.std()) < 0.25 * v.std(), k
    model.load_state_dict(start)
    export_model(model.eval(), (3, SIDE, SIDE), tmp_path / "exported")
    assert about(tmp_path / "m")["vein.graph"] == about(tmp_path / "exported")["vein.graph"]


class ConvNext(nn.Module):
    """The network of `examples/custom_block`, built from torchvision's own block."""

    def __init__(self, classes, channels=3):
        super().__init__()
        self.stem = nn.Conv2d(channels, 24, 3, 2, 1)
        self.blocks = nn.Sequential(*[CNBlock(24, 1e-6, 0.0) for _ in range(2)])
        self.head = nn.Linear(24, classes)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


@pytest.mark.parametrize("name", [*CLASSIFIERS, "convnext"])
def test_one_step_from_the_same_weights(parity, tmp_path, name):
    torch.manual_seed(3)
    model = ConvNext(7) if name == "convnext" else torchvision_model(name, 7)
    warm_up(model)
    n, rate = CLASSIFIERS.get(name, 8), 0.1 if name == "convnext" else 0.002
    x, labels = pictures(n), torch.randint(0, 7, (n,))
    steady(model, x, labels, rate)
    parity("model", name, 7, SIDE, SIDE, tmp_path / "fresh")
    save_file(weights(model), tmp_path / "warm")
    parity("adopt", tmp_path / "fresh", tmp_path / "warm", tmp_path / "m")
    save_file({"x": nhwc(x), "labels": labels.float()}, tmp_path / "data")
    want = one_step(copy.deepcopy(model).double(), x.double(), labels, rate)
    # Otherwise the comparison would measure the test and not Vein.
    assert np.abs(np.subtract(one_step(model, x, labels, rate), want)).max() < 1e-4
    parity("learn", tmp_path / "m", tmp_path / "data", tmp_path / "out", rate)
    got = floats(tmp_path / "out.losses").tolist()
    print(f"{name}: {want[0]:.6f} -> {want[1]:.6f}, off by {abs(got[0] - want[0]):.1e} and {abs(got[1] - want[1]):.1e}")
    assert abs(want[1] - want[0]) > 1e-3  # the step counts
    assert np.abs(np.subtract(got, want)).max() < 1e-4
    model.load_state_dict(load_file(tmp_path / "out"))  # and the result loads straight back


# -- the detector


class Detector(FCOS):
    """torchvision's FCOS as it is, on pictures that are already prepared."""

    def __init__(self, name, classes, height, width):
        body = getattr(tv, name)()
        layers = [2, 3, 4]
        first = body.inplanes // 8
        backbone = BackboneWithFPN(
            body, {f"layer{k}": str(i) for i, k in enumerate(layers)}, [first * 2 ** (k - 1) for k in layers], 256,
            extra_blocks=LastLevelP6P7(256, 256))
        super().__init__(backbone, classes, min_size=height, max_size=width, image_mean=[0.0] * 3, image_std=[1.0] * 3)


def objects(n, classes, height, width):
    """Three boxes a picture, small to large, and none in the last picture."""
    out = []
    for _ in range(n - 1):
        size = torch.tensor([20.0, 60.0, 150.0])[:, None] * (0.7 + 0.6 * torch.rand(3, 2))
        middle = torch.rand(3, 2) * torch.tensor([width, height])
        low = (middle - size / 2).clamp(min=0)
        high = torch.minimum(middle + size / 2, torch.tensor([width, height]))
        out.append({"boxes": torch.cat([low, torch.maximum(high, low + 8)], 1), "labels": torch.randint(0, classes, (3,))})
    return out + [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)}]


def rows_of(targets):
    return torch.cat([torch.cat([torch.full((len(t["labels"]), 1), float(i)), t["labels"][:, None].float(), t["boxes"]], 1) for i, t in enumerate(targets)])


def to(kind, targets):
    return [{**t, "boxes": t["boxes"].to(kind)} for t in targets]


def detector_step(model, x, targets, rate):
    model.train()
    out = []
    for step in range(2):
        parts = model(list(x), to(x.dtype, targets))
        out.append([parts[k].item() for k in ("classification", "bbox_regression", "bbox_ctrness")])
        if step == 0:
            model.zero_grad()
            sum(parts.values()).backward()
            torch.optim.SGD(model.parameters(), rate).step()
    return np.array(out)


def steady(model, x, labels, rate):
    """Trains on until the step doesn't magnify rounding, which it does at some weights and not at
    others. Which ones depends on the processor. The judges are PyTorch's two ways to compute in
    `f32`, with oneDNN and without; Vein's answer plays no part."""
    for _ in range(12):
        want, off = one_step(copy.deepcopy(model).double(), x.double(), labels, rate), 0.0
        for fast in (True, False):
            with torch.backends.mkldnn.flags(enabled=fast):
                off = max(off, np.abs(np.subtract(one_step(copy.deepcopy(model), x, labels, rate), want)).max())
        if off < 1e-5:
            return
        warm_up(model, 10)
    raise AssertionError(f"PyTorch's own f32 is off by {off:.1e}")


def warm_detector(name, classes, height, width, steps):
    """Detectors are trained on the body of a classifier, and so is this one."""
    whole = torchvision_model(name, 7)
    warm_up(whole)
    model = Detector(name, classes, height, width).train()
    model.backbone.body.load_state_dict({k: v for k, v in whole.state_dict().items() if not k.startswith("fc.")})
    o = torch.optim.SGD(model.parameters(), 0.002, momentum=0.9)
    for _ in range(steps):
        o.zero_grad()
        x = nn.functional.interpolate(torch.randn(4, 3, height // 8, width // 8), size=(height, width), mode="bilinear") * 1.5
        sum(model(list(x), objects(4, classes, height, width)).values()).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        o.step()
    return model


@pytest.mark.parametrize("name", ["resnet18", "resnet50"])
def test_the_detector_learns_as_torchvisions(parity, tmp_path, name):
    torch.manual_seed(4)
    classes, height, width = 6, 128, 256
    parity("model", f"fcos_{name}", classes, height, width, tmp_path / "fresh")
    start, plain = load_file(tmp_path / "fresh"), weights(Detector(name, classes, height, width))
    assert set(start) == set(plain)
    for k, v in plain.items():
        assert start[k].shape == v.shape, k
        if v.numel() == 1 or v.std() == 0:
            assert torch.allclose(start[k], v, rtol=1e-6, atol=0), k
        elif v.numel() > 100:
            assert abs(start[k].std() - v.std()) < 0.25 * v.std(), k

    model = warm_detector(name, classes, height, width, 6)
    save_file(weights(model), tmp_path / "warm")
    parity("adopt", tmp_path / "fresh", tmp_path / "warm", tmp_path / "m")
    n, rate = 4, 0.002
    x = nn.functional.interpolate(torch.randn(n, 3, height // 8, width // 8), size=(height, width), mode="bilinear") * 1.5
    targets = objects(n, classes, height, width)
    save_file({"x": nhwc(x), "objects": rows_of(targets)}, tmp_path / "data")
    want = detector_step(copy.deepcopy(model).double(), x.double(), targets, rate)
    assert np.abs(detector_step(model, x, targets, rate) - want).max() < 1e-4
    parity("spot", tmp_path / "m", tmp_path / "data", tmp_path / "out", rate)
    got = floats(tmp_path / "out.losses").numpy().reshape(2, 3)
    print(f"fcos_{name}: {want[0].sum():.6f} -> {want[1].sum():.6f}, off by {np.abs(got - want).max():.1e}")
    assert abs(want[1].sum() - want[0].sum()) > 1e-3 and want[0].min() > 0.01
    assert np.abs(got - want).max() < 1e-4
    model.load_state_dict(load_file(tmp_path / "out"))


def test_the_detector_finds_the_same_boxes(parity, tmp_path):
    torch.manual_seed(5)
    classes, height, width = 6, 128, 256
    model = warm_detector("resnet18", classes, height, width, 20).eval()
    model.score_thresh = 0.05
    parity("model", "fcos_resnet18", classes, height, width, tmp_path / "fresh")
    save_file(weights(model), tmp_path / "warm")
    parity("adopt", tmp_path / "fresh", tmp_path / "warm", tmp_path / "m")
    x = nn.functional.interpolate(torch.randn(6, 3, 16, 32), size=(height, width), mode="bilinear") * 1.5
    save_file({"x": nhwc(x)}, tmp_path / "data")
    parity("find", tmp_path / "m", tmp_path / "data", tmp_path / "out", 0.05)
    got = floats(tmp_path / "out").reshape(-1, 7)
    with torch.no_grad():
        want = model(list(x))
    assert sum(len(w["scores"]) for w in want) > 60
    for i, w in enumerate(want):
        mine = got[got[:, 0] == i]
        assert torch.equal(mine[:, 1].long(), w["labels"])
        assert (mine[:, 2] - w["scores"]).abs().max() < 1e-5
        assert (mine[:, 3:] - w["boxes"]).abs().max() < 1e-3  # pixels


def test_the_detector_on_every_engine(parity, lib, tmp_path):
    torch.manual_seed(6)
    classes, height, width = 6, 128, 256
    model = warm_detector("resnet18", classes, height, width, 6).eval()
    parity("model", "fcos_resnet18", classes, height, width, tmp_path / "fresh")
    save_file(weights(model), tmp_path / "warm")
    parity("adopt", tmp_path / "fresh", tmp_path / "warm", tmp_path / "m")
    parity("convert", "onnx", tmp_path / "m", tmp_path / "m.onnx")
    x = nn.functional.interpolate(torch.randn(2, 3, 16, 32), size=(height, width), mode="bilinear") * 1.5
    with torch.no_grad():
        parts = model.head(list(model.backbone(x).values()))
    want = torch.cat([parts[k] for k in ("cls_logits", "bbox_regression", "bbox_ctrness")], 2).numpy()
    assert want.shape == (2, 682, classes + 5)
    found = {}
    for engine in ("core", "heme"):
        with lib.load(tmp_path / "m", engine=engine) as net:
            assert net.engine == engine
            found[engine] = net.run(nhwc(x).numpy()).reshape(want.shape)
    session = ort.InferenceSession(tmp_path / "m.onnx", providers=["CPUExecutionProvider"])
    found["onnx"] = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0].reshape(2, classes + 5, 682).transpose(0, 2, 1)
    for engine, got in found.items():
        assert np.abs(got - want).max() < 1e-4 * np.abs(want).max(), engine
