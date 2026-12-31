"""Model files in other formats, against ONNX's checker, ONNX Runtime and the reference GGUF reader."""
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
import torchvision.models as tv
from conftest import blood
from safetensors import safe_open
from safetensors.torch import load_file
from test_export import Levels, Mixed, settle
from test_training import Net, vit
from torch import nn
from vein import VeinError, export_model

ort.set_default_logger_severity(3)


@pytest.fixture(scope="module")
def convert(tmp_path_factory):
    path = tmp_path_factory.mktemp("files") / "parity"
    blood("vein.parity.main", "-o", path)
    return lambda kind, a, b: subprocess.run([str(path), "convert", kind, str(a), str(b)], check=True, capture_output=True)


class Rest(nn.Module):
    """What the other networks leave out: uneven adaptive pooling, ReLU6, an average that skips padding."""

    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 8, (2, 3), stride=(1, 2), padding=(1, 0), dilation=(2, 1))
        self.one = nn.Conv2d(8, 6, 1)

    def forward(self, x):
        x = F.relu6(self.a(x))
        x = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = F.adaptive_avg_pool2d(x, (5, 3))
        return F.interpolate(self.one(x), scale_factor=3)


NETS = {
    "small": (Net, (3, 12, 12)),
    "every other layer": (Mixed, (3, 16, 12)),
    "group norm and levels": (Levels, (3, 9, 7)),
    "the rest": (Rest, (3, 14, 17)),
    "vit": (vit, (3, 16, 16)),
    "resnet18": (lambda: tv.resnet18(num_classes=5), (3, 64, 64)),
    "mobilenet_v3_small": (lambda: tv.mobilenet_v3_small(num_classes=5), (3, 64, 64)),
    "densenet121": (lambda: tv.densenet121(num_classes=5), (3, 64, 64)),
}


def run_vein(lib, path, x):
    with lib.load(path) as model:
        return model.run(x.permute(0, 2, 3, 1).contiguous().numpy())


def channels_last(y):
    return np.moveaxis(y, 1, -1) if y.ndim == 4 else y


def distance(a, b):
    return np.abs(np.asarray(a).reshape(-1) - np.asarray(b).reshape(-1)).max() / np.abs(b).max()


@pytest.mark.parametrize("name", NETS)
def test_onnx_files_run_in_onnx_runtime(convert, lib, tmp_path, name):
    torch.manual_seed(1)
    make, shape = NETS[name]
    model = settle(make(), shape)
    export_model(model, shape, tmp_path / "m", preprocess="mean 0.5 0.5 0.5;std 0.5 0.5 0.5")
    convert("onnx", tmp_path / "m", tmp_path / "m.onnx")
    file = onnx.load(tmp_path / "m.onnx")
    onnx.checker.check_model(file, full_check=True)
    assert file.opset_import[0].version == 18
    x = torch.randn(3, *shape)
    with torch.no_grad():
        want = model(x).numpy()
    if want.ndim == 3:
        want = want.transpose(0, 2, 1)[:, :, None]  # rows of tokens leave as an image of height 1
    assert np.ptp(want) > 0
    session = ort.InferenceSession(tmp_path / "m.onnx", providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": x.numpy()})[0]
    assert got.shape == want.shape
    assert distance(got, want) < 1e-4
    assert distance(run_vein(lib, tmp_path / "m", x), channels_last(got)) < 1e-4
    # And back: the same tensors, the same description.
    convert("plain", tmp_path / "m.onnx", tmp_path / "back")
    before, after = load_file(tmp_path / "m"), load_file(tmp_path / "back")
    assert set(after) == {k for k in before if "num_batches" not in k}
    for k, v in after.items():
        assert torch.equal(v, before[k]), k
    with safe_open(tmp_path / "m", "pt") as a, safe_open(tmp_path / "back", "pt") as b:
        assert a.metadata() == b.metadata()


FOREIGN = {
    "small": (Net, (3, 12, 12)),
    "the rest": (Rest, (3, 14, 18)),
    "resnet18": (lambda: tv.resnet18(num_classes=5), (3, 64, 64)),
    "vgg11_bn": (lambda: tv.vgg11_bn(num_classes=5), (3, 224, 224)),
    "squeezenet1_1": (lambda: tv.squeezenet1_1(num_classes=5), (3, 64, 64)),
    "mobilenet_v2": (lambda: tv.mobilenet_v2(num_classes=5), (3, 64, 64)),
    "mobilenet_v3_small": (lambda: tv.mobilenet_v3_small(num_classes=5), (3, 64, 64)),
    "efficientnet_b0": (lambda: tv.efficientnet_b0(num_classes=5), (3, 64, 64)),
    "convnext_tiny": (lambda: tv.convnext_tiny(num_classes=5), (3, 64, 64)),
    "densenet121": (lambda: tv.densenet121(num_classes=5), (3, 64, 64)),
}


# PyTorch has two ONNX exporters, which write different nodes.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name,new", [(n, False) for n in FOREIGN] + [(n, True) for n in ("the rest", "resnet18", "mobilenet_v3_small", "densenet121")])
def test_onnx_files_from_pytorch_run_in_vein(lib, tmp_path, name, new):
    torch.manual_seed(2)
    make, shape = FOREIGN[name]
    model = settle(make(), shape) if name != "vgg11_bn" else make().eval()
    if name == "the rest":  # ONNX has no uneven adaptive pooling
        model.forward = lambda x: F.interpolate(model.one(F.avg_pool2d(F.relu6(model.a(x)), 3, 1, 1, count_include_pad=False)), scale_factor=2, mode="bilinear")
    more = {"dynamo": True, "external_data": False, "verbose": False} if new else {"dynamo": False}
    torch.onnx.export(model, (torch.randn(1, *shape),), str(tmp_path / "m.onnx"), opset_version=18, input_names=["x"], **more)
    x = torch.randn(2, *shape)
    with torch.no_grad():
        want = channels_last(model(x).numpy())
    assert np.ptp(want) > 0
    assert distance(run_vein(lib, tmp_path / "m.onnx", x), want) < 1e-4


@pytest.mark.filterwarnings("ignore")
def test_onnx_files_that_vein_cannot_follow_are_refused(lib, tmp_path):
    class Uneven(nn.Module):
        def forward(self, x):
            return F.max_pool2d(F.pad(x, (0, 1, 0, 1)), 2)

    class Order(nn.Module):
        def forward(self, x):
            return x.flatten(1)

    class Cubic(nn.Module):
        def forward(self, x):
            return F.interpolate(x, scale_factor=2, mode="bicubic")

    class Turned(nn.Module):
        def forward(self, x):
            return x.softmax(2)

    for k, m in enumerate((Uneven(), Order(), Cubic(), Turned(), vit().eval())):
        torch.onnx.export(m, torch.randn(1, 3, 16, 16), str(tmp_path / "m.onnx"), opset_version=18, dynamo=False)
        with pytest.raises(VeinError):
            lib.load(tmp_path / "m.onnx")


def test_an_edited_onnx_file_is_read_by_its_nodes(convert, lib, tmp_path):
    """The description inside a file that someone changed afterwards must not be trusted."""
    torch.manual_seed(3)
    model = settle(Net(), (3, 12, 12))
    export_model(model, (3, 12, 12), tmp_path / "m")
    convert("onnx", tmp_path / "m", tmp_path / "m.onnx")
    file = onnx.load(tmp_path / "m.onnx")
    relu = [n for n in file.graph.node if n.op_type == "Relu"]
    relu[-1].op_type = "Tanh"
    onnx.save(file, tmp_path / "e.onnx")
    x = torch.randn(2, 3, 12, 12)
    want = ort.InferenceSession(tmp_path / "e.onnx").run(None, {"input": x.numpy()})[0]
    assert distance(run_vein(lib, tmp_path / "m", x), want) > 1e-2
    assert distance(run_vein(lib, tmp_path / "e.onnx", x), want) < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gguf_files_hold_the_same_tensors(convert, lib, tmp_path, dtype):
    gguf = pytest.importorskip("gguf")
    torch.manual_seed(4)
    model = settle(Net(), (3, 12, 12))
    export_model(model, (3, 12, 12), tmp_path / "m", dtype=dtype)
    convert("gguf", tmp_path / "m", tmp_path / "m.gguf")
    want = load_file(tmp_path / "m")
    reader = gguf.GGUFReader(tmp_path / "m.gguf")
    assert {t.name for t in reader.tensors} == set(want)
    for t in reader.tensors:
        v = want[t.name]
        assert list(t.shape)[::-1] == list(v.shape)
        assert bytes(t.data.tobytes()) == v.reshape(-1).view(torch.uint8).numpy().tobytes(), t.name
    text = {k: str(f.parts[f.data[0]].tobytes(), "utf-8") for k, f in reader.fields.items() if k.startswith(("vein.", "general.arch"))}
    assert text["general.architecture"] == "vein" and text["vein.input"] == "12 12 3"
    convert("plain", tmp_path / "m.gguf", tmp_path / "back")
    after = load_file(tmp_path / "back")
    assert set(after) == set(want) and all(torch.equal(after[k], v) for k, v in want.items())
    x = torch.randn(2, 3, 12, 12)
    assert np.array_equal(run_vein(lib, tmp_path / "m.gguf", x), run_vein(lib, tmp_path / "m", x))


def test_gguf_files_from_the_reference_writer_load(lib, tmp_path):
    gguf = pytest.importorskip("gguf")
    torch.manual_seed(5)
    model = settle(Net(), (3, 12, 12))
    export_model(model, (3, 12, 12), tmp_path / "m")
    w = gguf.GGUFWriter(tmp_path / "m.gguf", "vein")
    with safe_open(tmp_path / "m", "pt") as f:
        for k, v in f.metadata().items():
            w.add_string(k, v)
    w.add_custom_alignment(64)
    w.add_array("numbers", [1, 2, 3])
    w.add_array("words", ["a", "bc"])
    w.add_bool("yes", True)
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            w.add_tensor(k, v.numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    x = torch.randn(2, 3, 12, 12)
    assert np.array_equal(run_vein(lib, tmp_path / "m.gguf", x), run_vein(lib, tmp_path / "m", x))


def test_a_vein_file_with_one_wrong_byte_is_refused(convert, lib, tmp_path):
    export_model(Net().eval(), (3, 12, 12), tmp_path / "m")
    convert("vein", tmp_path / "m", tmp_path / "m.vein")
    data = bytearray((tmp_path / "m.vein").read_bytes())
    lib.load(bytes(data)).close()
    data[-5] ^= 1
    with pytest.raises(VeinError):
        lib.load(bytes(data))
