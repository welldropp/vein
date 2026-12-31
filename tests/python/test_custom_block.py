"""A repository outside this one ships its own block, by the steps in `examples/custom_block/README.md`."""
import ctypes as ct
import json
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch
from conftest import ROOT
from safetensors.torch import load_file
from test_models import ConvNext

EXAMPLE = ROOT / "examples/custom_block"
SCRIPT = """
import { readFileSync } from "node:fs";
import { instantiate } from "./vein/sdk/wasm/vein.mjs";
const net = (await instantiate(readFileSync("myblock.wasm"))).load(readFileSync("tuned.safetensors"));
const x = new Float32Array(new Uint8Array(readFileSync("x")).buffer);
console.log(JSON.stringify({ shape: net.outputShape, out: [...net.run(x, 3)] }));
"""


def run(cwd, *args):
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, f"{args}: {done.stdout}{done.stderr}"
    return done.stdout


@pytest.fixture(scope="module")
def outside(tmp_path_factory):
    """The README's commands, with a snapshot of this working tree in place of the public address."""
    base = tmp_path_factory.mktemp("outside")
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "protocol.file.allow=always"]
    source = base / "source"
    source.mkdir()
    # Every file git knows or would add; Vein's own submodule stays out.
    for f in run(ROOT, "git", "ls-files", "-co", "--exclude-standard").splitlines():
        if (ROOT / f).is_file():
            (source / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, source / f)
    run(source, *git, "init", "-q")
    run(source, *git, "add", "-A")
    run(source, *git, "commit", "-qm", "snapshot")

    mine = base / "my-block"
    steps = re.search(r"## Start your own repository\n\n```sh\n(.*?)```", (EXAMPLE / "README.md").read_text(), re.S)[1].splitlines()
    assert steps[0] == "mkdir my-block && cd my-block && git init"
    mine.mkdir()
    run(mine, *git, "init", "-q")
    assert steps[1].startswith("git submodule add https://")
    run(mine, *git, "submodule", "add", "-q", source, "vein")
    for step in steps[2:5]:
        assert step.startswith("cp ")
        run(mine, "sh", "-ec", step)
    assert [s.split()[0] for s in steps[5:]] == ["blood", "blood"]
    return mine, steps[5:]


def test_an_outside_repository_ships_its_own_block(outside):
    mine, steps = outside
    # A name of its own, so that nothing of the example can be found in Vein by accident.
    for f in [*mine.glob("*/*.blood")]:
        if "vein" not in f.relative_to(mine).parts:
            f.write_text(re.sub(r"\bconvnext\b", "myblock", f.read_text()))
    tested = run(mine, "sh", "-ec", steps[0])
    assert re.search(r"passed=4 failed=0 skipped=0 refused=0", tested), tested
    said = run(mine, "sh", "-ec", steps[1])
    assert float(re.search(r"width: .* right ([\d.]+)", said)[1]) > 0.95, said

    # PyTorch loads the trained file into torchvision's block and gives the library's answers.
    run(mine, "blood", "build", "myblock.lib", "--emit", "cdylib", "-o", "libmyblock.so")
    model = ConvNext(2, channels=1)
    model.load_state_dict(load_file(mine / "tuned.safetensors"))
    x = torch.randn(3, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(x).numpy()
    c = ct.CDLL(str(mine / "libmyblock.so"))
    file = np.fromfile(mine / "tuned.safetensors", np.uint8)
    pixels, got = x.permute(0, 2, 3, 1).contiguous().numpy(), np.zeros((3, 2), np.float32)
    handle = ct.c_uint64()
    size, at = ct.c_size_t, lambda a: a.ctypes.data_as(ct.c_void_p)
    assert c.vein_model_load(at(file), size(file.size), ct.byref(handle)) == 1
    assert c.vein_model_run(handle, at(pixels), size(pixels.size), ct.c_uint32(3), at(got), size(got.size)) == 1
    assert c.vein_model_free(handle) == 1
    assert np.abs(want).max() > 1 and np.abs(got - want).max() < 1e-5

    # The browser module gives them too.
    if shutil.which("node") and shutil.which("wasm-ld"):
        run(mine, "blood", "build", "myblock.lib", "--opt", "s", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", "myblock.wasm")
        assert (mine / "myblock.wasm").stat().st_size < 500_000
        pixels.tofile(mine / "x")
        (mine / "t.mjs").write_text(SCRIPT)
        said = json.loads(run(mine, "node", "t.mjs"))
        assert said["shape"] == [1, 1, 2] and np.abs(np.reshape(said["out"], (3, 2)) - want).max() < 1e-5
        for f in ("x", "t.mjs"):
            (mine / f).unlink()

    # Vein itself wasn't edited, and doesn't know the block.
    assert run(mine / "vein", "git", "status", "--porcelain") == ""


def test_vein_refuses_the_file_without_the_block(outside, lib, tmp_path):
    from vein import VeinError

    mine, steps = outside
    if not (mine / "tuned.safetensors").exists():
        run(mine, "sh", "-ec", steps[1])
    with pytest.raises(VeinError) as e:
        lib.load(mine / "tuned.safetensors")
    assert e.value.status < 0 or e.value.status > 1
