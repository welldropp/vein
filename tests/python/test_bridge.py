import ctypes as ct
import io
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from conftest import ROOT
from vein import VeinError, export_model
from PIL import Image
from safetensors.torch import load_file
from torch import nn


def cnn(c=1, side=28, bias=True, k=3):
    s = side // 2 // 2
    return nn.Sequential(
        nn.Conv2d(c, 8, k, padding=k // 2, bias=bias), nn.ReLU(), nn.MaxPool2d(2),
        nn.Sequential(nn.Conv2d(8, 5, 3, padding="same"), nn.ReLU()), nn.MaxPool2d(2), nn.Dropout(0.5),
        nn.Flatten(), nn.Linear(5 * s * s, 16, bias=bias), nn.ReLU(), nn.Linear(16, 10),
    ).eval()


def compare(lib, model, shape, path, n=9, **kw):
    export_model(model, shape, path, **kw)
    x = torch.randn(n, *shape)
    with lib.load(path) as net, torch.no_grad():
        return np.abs(net.run(x.permute(0, 2, 3, 1).numpy()) - model(x).numpy()).max()


@pytest.mark.parametrize("c,side,bias,k", [(1, 28, True, 3), (3, 32, True, 5), (3, 15, False, 3), (2, 13, True, 1)])
def test_matches_pytorch(lib, tmp_path, c, side, bias, k):
    torch.manual_seed(c * side)
    assert compare(lib, cnn(c, side, bias, k), (c, side, side), tmp_path / "m") < 1e-5


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_files(lib, tmp_path, dtype):
    torch.manual_seed(1)
    model = cnn().to(dtype).float()  # weights that the half type holds exactly
    assert compare(lib, model, (1, 28, 28), tmp_path / "m", dtype=dtype) < 1e-5


def test_non_square_input(lib, tmp_path):
    model = nn.Sequential(nn.Conv2d(2, 3, 3, padding=1), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(3 * 4 * 7, 2)).eval()
    assert compare(lib, model, (2, 8, 14), tmp_path / "m") < 1e-5


def test_file_still_loads_in_pytorch(tmp_path):
    a, b = cnn(), cnn()
    export_model(a, (1, 28, 28), tmp_path / "m")
    b.load_state_dict(load_file(tmp_path / "m"))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_damaged_files_fail_cleanly(lib, tmp_path):
    export_model(cnn(), (1, 28, 28), tmp_path / "m")
    good = (tmp_path / "m").read_bytes()
    for cut in [0, 7, 8, 100, len(good) // 2, len(good) - 1]:
        with pytest.raises(VeinError) as e:
            lib.load(good[:cut])
        assert e.value.status == -7
    rng = np.random.default_rng(0)
    for _ in range(300):
        bad = bytearray(good)
        for at in rng.integers(0, 900, 3):
            bad[at] = rng.integers(0, 256)
        try:
            lib.load(bytes(bad)).close()
        except VeinError as e:
            assert e.status < 0, e  # refused, never trapped


@pytest.mark.parametrize("old,new,status", [
    (b"conv2d 0.weight", b"conv2d 1.weight", -6), (b"relu;maxpool k=2", b"relu;maxpool k=x", -4),
    (b'"28 28 1"', b'"28 27 1"', -5), (b'"28 28 1"', b'"28 28 0"', -5), (b'"28 28 1"', b'"28 28 x"', -4),
])
def test_wrong_graphs(lib, tmp_path, old, new, status):
    export_model(cnn(), (1, 28, 28), tmp_path / "m")
    data = (tmp_path / "m").read_bytes()
    assert old in data
    with pytest.raises(VeinError) as e:
        lib.load(data.replace(old, new))
    assert e.value.status == status


@pytest.mark.parametrize("engine", ["core", "heme"])
def test_handles_and_buffers(lib, tmp_path, engine):
    export_model(cnn(), (1, 28, 28), tmp_path / "m")
    net = lib.load(tmp_path / "m", engine)
    f32p = ct.POINTER(ct.c_float)
    x, out = np.zeros(784, np.float32), np.zeros(10, np.float32)
    run = lambda h, n_in, batch, n_out: lib._c.vein_model_run(  # noqa: E731
        h, x.ctypes.data_as(f32p), n_in, batch, out.ctypes.data_as(f32p), n_out)
    h = net._handle
    assert run(h, 784, 1, 10) == 1
    assert run(h, 783, 1, 10) == -1 and run(h, 784, 0, 10) == -1 and run(h, 784, 2**32 - 1, 10) == -1
    assert run(h, 784, 1, 9) == -3
    assert run(0, 784, 1, 10) == -2 and run(h ^ 1 << 40, 784, 1, 10) == -2
    net.close()
    net.close()
    assert run(h, 784, 1, 10) == -2 and lib._c.vein_model_free(h) == -2
    with pytest.raises(ValueError):
        net.run(np.zeros((1, 1, 28, 28), np.float32))


def test_a_trap_is_never_reported_as_success(lib):
    handle = ct.c_uint64(5)
    status = lib._c.vein_model_load(None, 8, ct.byref(handle))  # NULL with a non-zero length
    assert status == 0
    assert lib._c.blood_last_trap_msg()
    with pytest.raises(VeinError, match="trapped"):
        lib._call("vein_model_load", None, 8, ct.byref(handle))


def test_threads_share_one_model(lib, tmp_path):
    model = cnn()
    export_model(model, (1, 28, 28), tmp_path / "m")
    x = np.random.default_rng(0).normal(size=(40, 4, 28, 28, 1)).astype(np.float32)
    with lib.load(tmp_path / "m") as net:
        want = [net.run(b) for b in x]
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(net.run, x))
    assert all(np.array_equal(a, b) for a, b in zip(want, got))


def test_images(lib):
    rgb = np.random.default_rng(0).integers(0, 256, (20, 31, 3), np.uint8)
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, "PNG")
    png = f.getvalue()
    assert lib.image_size(png) == (31, 20)
    out = lib.decode_image(png)
    assert np.array_equal(out[..., :3], rgb) and (out[..., 3] == 255).all()
    assert lib.decode_image(png, (28, 28)).shape == (28, 28, 4)
    jpeg = (ROOT / "image/fixtures/jpeg/baseline.jpg").read_bytes()
    assert lib.decode_image(jpeg).shape[:2] == lib.image_size(jpeg)[::-1]
    for bad, status in [(png[:60], -8), (b"not an image at all", -9)]:
        with pytest.raises(VeinError) as e:
            lib.decode_image(bad, (4, 4))
        assert e.value.status == status


OURS = {"vein_cabi_VeinItem": "vein_item", "vein_cabi_VeinObject": "vein_object", "vein_cabi_VeinRecipe": "vein_recipe"}


def test_header_matches_the_library(built, tmp_path):
    """Including both headers makes the C compiler reject any prototype that differs."""
    out, so = built
    cc = shutil.which("clang") or shutil.which("cc")
    theirs = (out / "generated.h").read_text()
    names = [l.split("(")[0].split()[-1] for l in theirs.splitlines() if l.startswith("extern") and " vein_" in l]
    ours = (ROOT / "sdk/include/vein.h").read_text()
    assert len(names) == 33 and all(f" {n}(" in ours for n in names)
    assert set(re.findall(r"^\w[\w ]*\*?(vein_\w+)\(", ours, re.M)) == set(names)
    # The structs have the same fields in the same places; the prototypes then take ours.
    checks = []
    for made, name in OURS.items():
        fields = re.findall(r"^    (\w+) (\w+);", re.search(rf"struct {made} {{(.*?)}}", theirs, re.S)[1], re.M)
        assert len(fields) >= 6
        checks += [f"offsetof({made}, {f}) == offsetof({name}, {f}) && sizeof((({made} *)0)->{f}) == sizeof((({name} *)0)->{f})"
                   for _, f in fields] + [f"sizeof({made}) == sizeof({name})"]
        theirs = re.sub(rf"^(extern.*)\b{made}\b", rf"\1{name}", theirs, flags=re.M)
    (tmp_path / "generated.h").write_text(theirs)
    (tmp_path / "t.c").write_text(
        f'#include "{ROOT}/sdk/include/vein.h"\n#include "{tmp_path}/generated.h"\n'
        "int main(void) { vein_model m = 9; uint32_t d[6];\n"
        f"  if (!({' && '.join(checks)})) return 2;\n"
        "  if (vein_model_load_device(0, 0, VEIN_DEVICE_GPU, &m) != VEIN_E_UNSUPPORTED || m) return 3;\n"
        "  if (vein_model_load_device(0, 0, 99, &m) != VEIN_E_ARGUMENT || m) return 4;\n"
        "  if (vein_model_load_device(0, 0, VEIN_DEVICE_EDGE, &m) != VEIN_E_WEIGHTS || m) return 5;\n"
        "  return vein_abi_version() == VEIN_ABI_VERSION && vein_model_load(0, 0, &m) == VEIN_E_WEIGHTS\n"
        "    && m == 0 && vein_model_shape(m, d, 6) == VEIN_E_HANDLE ? 0 : 1; }\n")
    subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", tmp_path / "t.c", so,
                    f"-Wl,-rpath,{out}", "-o", tmp_path / "t"], check=True)
    subprocess.run([tmp_path / "t"], check=True)


def test_bridge_declares_every_function():
    """bridge.py sets the argument types of all functions in the header."""
    declared = re.findall(r'\("(vein_\w+)", (?:u32|i32), \[', (ROOT / "sdk/python/vein/bridge.py").read_text())
    header = re.findall(r"^\w[\w ]*\*?(vein_\w+)\(", (ROOT / "sdk/include/vein.h").read_text(), re.M)
    assert sorted(declared) == sorted(header)


def test_wasm_exports_are_a_subset():
    """Every function of the WebAssembly module exists in libvein too."""
    names = lambda *files: set(re.findall(r'@export\("(\w+)"\)', "".join(p.read_text() for p in files)))  # noqa: E731
    wasm = names(ROOT / "sdk/wasm/exports.blood")
    assert names(ROOT / "sdk/native/model.blood") - wasm == {"vein_model_load_engine", "vein_model_engine"}
    assert wasm < names(*(ROOT / "sdk/native").glob("*.blood"))


def test_engines_agree(lib, tmp_path):
    export_model(cnn(), (1, 28, 28), tmp_path / "m")
    x = np.random.default_rng(1).normal(size=(5, 28, 28, 1)).astype(np.float32)
    with lib.load(tmp_path / "m") as a, lib.load(tmp_path / "m", engine="heme") as b:
        assert (a.engine, b.engine) == ("core", "heme") and a.input_shape == b.input_shape
        for n in (5, 1, 5):  # Heme rebuilds its graph when the batch changes
            assert np.abs(a.run(x[:n]) - b.run(x[:n])).max() < 1e-5
    padded = nn.Sequential(nn.AvgPool2d(3, 1, 1), nn.Flatten(), nn.Linear(64, 2)).eval()
    export_model(padded, (1, 8, 8), tmp_path / "p")
    with lib.load(tmp_path / "p", engine="heme") as c:
        assert c.engine == "core"  # left to the core engine


def test_small_convolution_retains_sub_ulp_terms(lib, tmp_path):
    # Each product is too small to change 1.0 in float32. Their sum is exact.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = nn.Sequential(nn.Conv2d(128, 3, 3)).eval()
        model[0].weight.fill_(2.0 ** -25)
        model[0].bias.fill_(1.0)
        export_model(model, (128, 3, 3), tmp_path / "small")
    with lib.load(tmp_path / "small", engine="core") as net:
        actual = net.run(np.ones((1, 3, 3, 128), np.float32))
    np.testing.assert_array_equal(actual, np.full((1, 3), 1 + 1152 * 2.0 ** -25, np.float32))
