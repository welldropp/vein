# SPDX-License-Identifier: MIT
"""The wheel holds everything it needs, and installs and runs away from the repository."""
import importlib.util
import os
import subprocess
import sys
import zipfile

import pytest
from conftest import ROOT

SCRIPT = """
import sys
from pathlib import Path
import numpy as np
import vein
from vein.bridge import _find_library

home = Path(vein.__file__).parent
assert home.is_relative_to(sys.prefix) and Path(_find_library()).parent == home, home
net = vein.reference("resnet18", 2, (32, 32))
x = np.random.default_rng(0).normal(size=(4, 32, 32, 3)).astype(np.float32)
with vein.Trainer(net) as t:
    losses = [t.step(x, [0, 1, 0, 1], 1e-3) for _ in range(4)]
    with t.model() as m:
        assert m.run(x).shape == (4, 2)
assert losses[-1] < losses[0] and "torch" not in sys.modules
"""


@pytest.mark.parametrize("name", ["vein", "vein-cv"])
def test_wheel(built, tmp_path, name):
    if not importlib.util.find_spec("setuptools"):
        pytest.skip("needs setuptools")
    clean = {k: v for k, v in os.environ.items() if k not in ("VEIN_LIB", "PYTHONPATH")}
    subprocess.run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "--no-build-isolation", "-w", tmp_path, ROOT / "sdk/python"],
                   check=True, env={**clean, "VEIN_LIB": str(built[1]), "VEIN_DIST_NAME": name})
    stem = name.replace("-", "_")
    [wheel] = tmp_path.glob(f"{stem}-*-py3-none-*.whl")
    assert wheel.stem.split("-")[-1].startswith(("manylinux_2_", "macosx_"))
    names = zipfile.ZipFile(wheel).namelist()
    for need in (built[1].name, "licenses/LICENSE", "licenses/THIRD_PARTY_LICENSES.md", "licenses/blood-THIRD-PARTY-NOTICES.md"):
        assert f"vein/{need}" in names
    assert all(n.startswith(("vein/", f"{stem}-")) for n in names)
    home = tmp_path / "env"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", home], check=True)
    python = home / "bin/python"
    subprocess.run([python, "-m", "pip", "install", "-q", "--no-deps", "--no-index", wheel], check=True, env=clean)
    subprocess.run([python, "-c", SCRIPT], check=True, cwd=tmp_path, env=clean)
    said = subprocess.run([python, "-m", "pip", "show", name], check=True, env=clean, capture_output=True, text=True).stdout
    assert f"Name: {name}\n" in said
