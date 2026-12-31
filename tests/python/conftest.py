"""Builds libvein and the gradient dump once per test run. Needs `blood` and a C compiler."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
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
