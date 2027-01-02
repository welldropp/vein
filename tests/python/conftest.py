"""Builds each product once per test run. Needs `blood` and a C compiler."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Room for `blood test` inside a test on a busy machine; its own limit is 30 seconds.
os.environ.setdefault("BLOOD_TEST_TIMEOUT_MS", "120000")
sys.path.insert(0, str(ROOT / "sdk/python"))


def blood(*args):
    subprocess.run(["blood", "build", *map(str, args)], cwd=ROOT, check=True)


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    name = "libvein.dylib" if sys.platform == "darwin" else "libvein.so"
    blood("vein.native", "--emit", "cdylib", "--emit-header", out / "generated.h", "-o", out / name)
    return out, out / name


@pytest.fixture(scope="session")
def lib(built):
    from vein import Library

    return Library(built[1])


@pytest.fixture(scope="module")
def default_library(lib):
    """Use this session's native build for SDK calls without an explicit library."""
    from vein import bridge

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bridge, "_default", lib)
        yield


@pytest.fixture(scope="session")
def wasm(tmp_path_factory):
    if not (shutil.which("node") and shutil.which("wasm-ld")):
        pytest.skip("needs node and wasm-ld")
    out = tmp_path_factory.mktemp("wasm") / "vein.wasm"
    blood("vein.wasm", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", out)
    return out


@pytest.fixture(scope="session")
def cli(tmp_path_factory):
    """Runs the `vein` program and returns what it printed."""
    program = tmp_path_factory.mktemp("cli") / "vein"
    blood("vein.cli.main", "-o", program)

    def run(*args, status=0):
        done = subprocess.run([program, *map(str, args)], capture_output=True, text=True)
        assert done.returncode == status, done.stderr
        return done.stdout if status == 0 else done.stderr

    return run


@pytest.fixture(scope="session")
def detector(lib, tmp_path_factory):
    """A small detector that has learned the scenes, as a file. Training it here tests the trainer."""
    import torch
    import vein
    from tiny import EPOCHS, KINDS, SIDE, STEPS, TinyDetector, png, scene

    path = tmp_path_factory.mktemp("detector") / "m"
    torch.manual_seed(1)
    vein.export_model(TinyDetector(), (3, SIDE, SIDE), path, preprocess=STEPS, postprocess="fcos", labels=KINDS)
    samples = [(png(rgb), rows) for rgb, rows in map(scene, range(8))]
    loader = vein.DataLoader(samples, (SIDE, SIDE), STEPS, batch_size=8, seed=1, lib=lib)
    with vein.Trainer(path, clip=10.0, lib=lib) as t:
        losses = t.fit(loader, epochs=EPOCHS, rate=1e-2)
        assert losses[-1] < 0.35 * losses[0] and t.steps == EPOCHS
        return t.to_bytes()
