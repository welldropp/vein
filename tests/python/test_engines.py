"""Both engines must give PyTorch's answers. Also prints the table in docs/BENCHMARKS.md."""
import ctypes as ct
import sys
import time

import numpy as np
import pytest
import torch
from conftest import blood
from vein import export_sequential
from torch import nn

U8, F32 = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.uint8, np.float32))
CASES = [(1, 28, 8, 16, 1), (1, 28, 8, 16, 64), (3, 64, 32, 64, 1), (3, 64, 32, 64, 64), (3, 224, 32, 64, 1)]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("probe") / ("p.dylib" if sys.platform == "darwin" else "p.so")
    blood("probe", "--emit", "cdylib", "-o", path)
    f = ct.CDLL(str(path)).probe_engine_ns
    f.argtypes = [U8, ct.c_size_t, F32, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_uint32, F32, ct.c_size_t]
    f.restype = ct.c_uint64
    return f


@pytest.mark.parametrize("c,side,a,b,n", CASES)
def test_engine_matches_pytorch(engine, tmp_path, capsys, c, side, a, b, n):
    torch.manual_seed(0)
    s = side // 4
    model = nn.Sequential(
        nn.Conv2d(c, a, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(b * s * s, 10)).eval()
    export_sequential(model, (c, side, side), tmp_path / "m")
    file = np.fromfile(tmp_path / "m", np.uint8)
    x = torch.randn(n, c, side, side)
    nhwc = x.permute(0, 2, 3, 1).contiguous().numpy()
    best = 1e9
    with torch.no_grad():
        for _ in range(15):
            t = time.perf_counter()
            want = model(x)
            best = min(best, time.perf_counter() - t)
    row = [f"{best * 1e3:.2f}"]
    for which in (0, 1):
        out = np.zeros((n, 10), np.float32)
        ns = engine(file, file.size, nhwc, nhwc.size, n, which, 15, out, out.size)
        assert ns > 0
        assert np.abs(out - want.numpy()).max() < 1e-5
        row.append(f"{ns / 1e6:.2f}")
    with capsys.disabled():
        print(f"\n{c}x{side}x{side}, batch {n}: PyTorch {row[0]} ms, core {row[1]} ms, Heme {row[2]} ms ({torch.get_num_threads()} threads)")
