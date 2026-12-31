# SPDX-License-Identifier: MIT OR Apache-2.0
"""Times real networks on both Vein engines, PyTorch and ONNX Runtime. Writes a Markdown table.

    pip install torch torchvision safetensors onnx onnxscript onnxruntime
    python tools/bench_models.py [threads]

Weights are random: speed doesn't depend on them. The engines are timed in turn, several rounds,
and the fastest run counts, because other programs on the machine can only slow a run down.
"""
import ctypes as ct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchvision.models as tv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk/python"))
from vein import export_model  # noqa: E402

threads = int(sys.argv[1]) if len(sys.argv) > 1 else torch.get_num_threads()
torch.set_num_threads(threads)
U8, F32 = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.uint8, np.float32))

print("| Network | Batch | Vein core | Vein with Heme | PyTorch | ONNX Runtime |\n|---|---|---|---|---|---|")
with tempfile.TemporaryDirectory() as tmp:
    so = Path(tmp) / ("p.dylib" if sys.platform == "darwin" else "p.so")
    subprocess.run(["blood", "build", "probe", "--emit", "cdylib", "-o", so], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    engine = ct.CDLL(str(so)).probe_engine_ns
    engine.argtypes = [U8, ct.c_size_t, F32, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_uint32, F32, ct.c_size_t]
    engine.restype = ct.c_uint64
    for name, batch in [("mobilenet_v2", 1), ("mobilenet_v3_small", 1), ("resnet18", 1), ("resnet18", 8), ("resnet50", 1), ("vit_b_16", 1)]:
        model = getattr(tv, name)().eval()
        x = torch.randn(batch, 3, 224, 224)
        export_model(model, (3, 224, 224), f"{tmp}/m")
        torch.onnx.export(model, (x,), f"{tmp}/m.onnx", input_names=["x"], dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(f"{tmp}/m.onnx", options, providers=["CPUExecutionProvider"])
        file, nhwc = np.fromfile(f"{tmp}/m", np.uint8), x.permute(0, 2, 3, 1).contiguous().numpy()
        out = np.zeros((batch, 1000), np.float32)
        best = [1e9] * 4

        def keep(i, seconds):
            best[i] = min(best[i], seconds * 1e3)

        with torch.inference_mode():
            for _ in range(4):
                for which in (0, 1):
                    keep(which, engine(file, file.size, nhwc, nhwc.size, batch, which, 4, out, out.size) / 1e9)
                for _ in range(4):
                    t = time.perf_counter()
                    model(x)
                    keep(2, time.perf_counter() - t)
                    t = time.perf_counter()
                    session.run(None, {"x": x.numpy()})
                    keep(3, time.perf_counter() - t)
        low = min(best)
        print(f"| {name} | {batch} | " + " | ".join(f"**{b:.1f}**" if b == low else f"{b:.1f}" for b in best) + " |", flush=True)
