# SPDX-License-Identifier: MIT
"""Memory and size: the peak memory of a whole process that loads a network and runs it 20 times,
the heap allocations of one run in Vein, and what each program takes on disk.

    blood build vein.native --emit cdylib -o build/libvein.so
    blood build vein.cli.main -o build/vein
    blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
    blood build probe --emit cdylib -o build/libprobe.so
    python tools/bench_memory.py
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = f"import sys; sys.path.insert(0, {str(ROOT / 'sdk/python')!r})\n"
X = "import numpy as np\nx = np.full((1, 224, 224, 3), 0.3, np.float32)\n"
PROGRAMS = {
    "Python and NumPy alone": X,
    "Vein from Python": SDK + X + "import vein\nnet = vein.load(sys.argv[1])\nfor _ in range(20): net.run(x)",
    "ONNX Runtime from Python": X + """
import sys, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1] + ".onnx", providers=["CPUExecutionProvider"])
for _ in range(20): s.run(None, {s.get_inputs()[0].name: x.transpose(0, 3, 1, 2).copy()})""",
    "PyTorch from Python": X + """
import sys, torch, torchvision
from safetensors.torch import load_file
net = getattr(torchvision.models, sys.argv[2])().eval()
net.load_state_dict(load_file(sys.argv[1]))
t = torch.from_numpy(x).permute(0, 3, 1, 2)
with torch.inference_mode():
    for _ in range(20): net(t)""",
}
MAKE = """
import vein
for n in sys.argv[2:]:
    open(f"{sys.argv[1]}/{n}", "wb").write(vein.reference(n, 1000))
    vein.convert(f"{sys.argv[1]}/{n}", f"{sys.argv[1]}/{n}.onnx")"""
NODE = """
import { readFileSync } from "node:fs";
const { instantiate } = await import(process.argv[1]);
const net = (await instantiate(readFileSync(process.argv[2]))).load(readFileSync(process.argv[3]));
for (let i = 0; i < 20; i++) net.run(new Float32Array(224 * 224 * 3).fill(0.3));"""
ALLOCS = """
import ctypes, sys
import numpy as np
f = ctypes.CDLL(sys.argv[2]).probe_run_allocs
f.restype = ctypes.c_double
f.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
x, data = np.full((1, 224, 224, 3), 0.3, np.float32), open(sys.argv[1], "rb").read()
print(f(data, len(data), x.ctypes.data, x.size, 1))"""


def peak(command) -> float:
    child = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    _, status, use = os.wait4(child.pid, 0)
    child.returncode = status
    if status:
        raise SystemExit(f"failed: {command[0]}")
    return use.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def on_disk(package: str) -> float:
    home = Path(importlib.util.find_spec(package).origin).parent
    # onnxruntime and torch keep some libraries in a folder beside the package.
    return sum(f.stat().st_size for d in (home, *home.parent.glob(f"{package}.libs")) for f in d.rglob("*") if f.is_file()) / 1e6


networks = ["mobilenet_v2", "resnet50"]
with tempfile.TemporaryDirectory() as tmp:
    # Elsewhere, because on Linux a new process starts with the peak of the one that made it.
    subprocess.run([sys.executable, "-c", SDK + MAKE, tmp, *networks, "resnet18", "vit_b_16"], check=True)
    print("Peak memory, MB\n\n| Program | " + " | ".join(networks) + " |\n|---|---|---|")
    for name, code in PROGRAMS.items():
        print(f"| {name} | " + " | ".join(f"{peak([sys.executable, '-c', code, f'{tmp}/{n}', n]):.0f}" for n in networks) + " |", flush=True)
    print("| `vein bench`, no Python | " + " | ".join(f"{peak([ROOT / 'build/vein', 'bench', f'{tmp}/{n}', '--seconds', '1']):.0f}" for n in networks) + " |")
    print("| WebAssembly in Node.js | " + " | ".join(
        f"{peak(['node', '--input-type=module', '-e', NODE, ROOT / 'sdk/wasm/vein.mjs', ROOT / 'build/vein.wasm', f'{tmp}/{n}']):.0f}" for n in networks) + " |")
    print("| `node` alone | " + " | ".join([f"{peak(['node', '-e', '0']):.0f}"] * 2) + " |")

    print("\nHeap allocations of one run\n\n| Network | 1 thread | 4 threads |\n|---|---|---|")
    for n in ["mobilenet_v2", "resnet18", "resnet50", "vit_b_16"]:
        counts = [float(subprocess.run([sys.executable, "-c", ALLOCS, f"{tmp}/{n}", ROOT / "build/libprobe.so"], check=True, capture_output=True,
                                       text=True, env={**os.environ, "BLOOD_THREADS": str(t)}).stdout) for t in (1, 4)]
        print(f"| {n} | {counts[0]:.0f} | {counts[1]:.0f} |", flush=True)

print("\n| On disk | MB |\n|---|---|")
for name, path in [("`vein.wasm`", "vein.wasm"), ("`libvein.so`", "libvein.so"), ("`vein`, the command", "vein")]:
    print(f"| {name} | {(ROOT / 'build' / path).stat().st_size / 1e6:.2f} |")
for package in ("onnxruntime", "torch", "cv2"):
    print(f"| Python package `{package}` | {on_disk(package):.0f} |")
