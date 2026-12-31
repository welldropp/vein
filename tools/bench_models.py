# SPDX-License-Identifier: MIT
"""Times networks alone, without pictures: both Vein engines, the browser module, PyTorch and ONNX
Runtime. Writes a Markdown table.

    blood build vein.native --emit cdylib -o build/libvein.so
    blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
    python tools/bench_models.py [threads]

Weights are random: speed doesn't depend on them. The programs take turns for several rounds and
the fastest run counts, because other programs on the machine can only slow a run down. Vein is
timed from Python, through its C interface. WebAssembly has one thread whatever `threads` says.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

threads = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
if os.environ.get("BLOOD_THREADS") != str(threads):  # libvein reads what the process started with
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "BLOOD_THREADS": str(threads)})

import warnings

import onnxruntime as ort
import torch
import torchvision.models as tv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk/python"))
import vein  # noqa: E402

NODE = """
import { readFileSync } from "node:fs";
const { instantiate } = await import(process.argv[2]);
const net = (await instantiate(readFileSync(process.argv[3]))).load(readFileSync(process.argv[4]));
const x = new Float32Array(net.inputShape.reduce((a, b) => a * b)).fill(0.3);
let best = Infinity;
for (let i = 0; i < 6; i++) { const t = performance.now(); net.run(x); best = Math.min(best, performance.now() - t); }
console.log(best);
"""

warnings.filterwarnings("ignore")  # the older ONNX exporter announces that it is older
torch.set_num_threads(threads)
print("| Network | Batch | Vein | Vein with Heme | Vein in WebAssembly | PyTorch | ONNX Runtime |\n|---|---|---|---|---|---|---|")
with tempfile.TemporaryDirectory() as tmp:
    for name, batch in [("mobilenet_v2", 1), ("mobilenet_v3_small", 1), ("resnet18", 1), ("resnet18", 8), ("resnet50", 1), ("vit_b_16", 1)]:
        model = getattr(tv, name)().eval()
        x = torch.randn(batch, 3, 224, 224)
        vein.export(model, (3, 224, 224), f"{tmp}/m")
        torch.onnx.export(model, (x,), f"{tmp}/m.onnx", input_names=["x"], dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(f"{tmp}/m.onnx", options, providers=["CPUExecutionProvider"])
        nchw, nhwc = x.numpy(), x.permute(0, 2, 3, 1).contiguous().numpy()
        core, heme = vein.load(f"{tmp}/m", "core"), vein.load(f"{tmp}/m", "heme")
        runs = [lambda: core.run(nhwc), lambda: heme.run(nhwc), None, lambda: model(x), lambda: session.run(None, {"x": nchw})]
        best = [float("inf")] * len(runs)
        with torch.inference_mode():
            for _ in range(4):
                for i, run in enumerate(runs):
                    for _ in range(4 if run else 0):
                        t = time.perf_counter()
                        run()
                        best[i] = min(best[i], (time.perf_counter() - t) * 1e3)
        if batch == 1:
            best[2] = float(subprocess.run(
                ["node", "--input-type=module", "-", ROOT / "sdk/wasm/vein.mjs", ROOT / "build/vein.wasm", f"{tmp}/m"],
                input=NODE, text=True, capture_output=True, check=True).stdout)
        low = min(best)
        cells = ("" if b == float("inf") else f"**{b:.1f}**" if b == low else f"{b:.1f}" for b in best)
        print(f"| {name} | {batch} | " + " | ".join(cells) + " |", flush=True)
