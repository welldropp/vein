# SPDX-License-Identifier: MIT OR Apache-2.0
"""``python -m vein``: export an untrained network and compare Vein with PyTorch."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .bridge import Library
from .export_fx import export_model


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(784, 10),
    ).eval()
    x = torch.randn(32, 1, 28, 28)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.safetensors"
        export_model(model, (1, 28, 28), path)
        with Library().load(path) as net:
            ours = net.run(x.permute(0, 2, 3, 1).numpy())
    with torch.no_grad():
        theirs = model(x).numpy()
    print(f"32 images, largest difference from PyTorch: {np.abs(ours - theirs).max():.2e}")


if __name__ == "__main__":
    main()
