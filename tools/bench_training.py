# SPDX-License-Identifier: MIT
"""Times one training step in Vein and in PyTorch, both on the CPU.

    python tools/bench_training.py
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk/python"))

import numpy as np
import torch
import torchvision
import vein


def fastest(step, count=6):
    times = []
    for _ in range(count):
        start = time.perf_counter()
        step()
        times.append(time.perf_counter() - start)
    return min(times[1:]) * 1000


print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} threads; fastest of 5 steps after the first, in ms")
print(f"{'network':14} {'side':>5} {'batch':>5} {'trained':>8} {'Vein':>8} {'PyTorch':>8}")
for name, side, batch in [("resnet18", 64, 16), ("resnet18", 224, 8), ("mobilenet_v2", 224, 8)]:
    for head in (False, True):
        torch.manual_seed(0)
        model = getattr(torchvision.models, name)(num_classes=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m"
            vein.export_model(model.eval(), (3, side, side), path)
            trainer = vein.Trainer(path)
        model.train()
        if head:
            last = "fc." if name == "resnet18" else "classifier."
            trainer.freeze()
            trainer.unfreeze(last)
            for n, p in model.named_parameters():
                p.requires_grad = n.startswith(last)
            for m in model.modules():  # Vein's frozen batch norms keep their statistics too
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.eval()
        x, y = torch.randn(batch, 3, side, side), torch.arange(batch) % 10
        ours, labels = x.permute(0, 2, 3, 1).contiguous().numpy(), y.numpy().astype(np.uint32)
        optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], 1e-3)

        def step():
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            optimiser.step()

        with trainer:
            a = fastest(lambda: trainer.step(ours, labels, 1e-3))
        b = fastest(step)
        print(f"{name:14} {side:5} {batch:5} {'head' if head else 'all':>8} {a:8.1f} {b:8.1f}", flush=True)
