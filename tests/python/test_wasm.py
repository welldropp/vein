"""The WebAssembly build must give PyTorch's answers and stay under its size limit."""
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch
from conftest import ROOT, blood
from hema import export_sequential
from test_bridge import cnn

LIMIT = 500_000

SCRIPT = """
import { readFileSync } from "node:fs";
import { instantiate } from "%s";
const [wasm, model, input] = process.argv.slice(2).map((p) => readFileSync(p));
const hema = await instantiate(wasm);
const x = new Float32Array(new Uint8Array(input).buffer);
let last;
for (let i = 0; i < 50; i++) { const net = hema.load(model); last = net.run(x, 3); net.free(); }
let status; try { hema.load(model.subarray(0, 50)); } catch (e) { status = e.status; }
console.log(JSON.stringify({ out: [...last], status }));
"""


@pytest.mark.skipif(not (shutil.which("node") and shutil.which("wasm-ld")), reason="needs node and wasm-ld")
def test_wasm(tmp_path):
    wasm = tmp_path / "hema.wasm"
    blood("hema.wasm", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", wasm)
    assert wasm.stat().st_size < LIMIT
    torch.manual_seed(3)
    model, x = cnn(), torch.randn(3, 1, 28, 28)
    export_sequential(model, (1, 28, 28), tmp_path / "m")
    x.permute(0, 2, 3, 1).numpy().tofile(tmp_path / "x")
    (tmp_path / "t.mjs").write_text(SCRIPT % (ROOT / "sdk/wasm/hema.mjs"))
    run = subprocess.run(["node", tmp_path / "t.mjs", wasm, tmp_path / "m", tmp_path / "x"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    with torch.no_grad():
        want = model(x).numpy().ravel()
    assert np.abs(np.array(got["out"]) - want).max() < 1e-5
    assert got["status"] == -7
