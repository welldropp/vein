# SPDX-License-Identifier: MIT
"""Trains a small detector on the pictures that shapes.py makes. It takes about half a minute.

    python examples/shapes.py shapes
    python examples/detector.py shapes detector.safetensors

The network is written in PyTorch and exported with fresh weights; Vein trains it. Its output is laid
out like that of an FCOS network (Tian et al. 2019), which Vein turns into boxes.
"""
import sys
from pathlib import Path

import torch
from torch import nn

SIDE = 128
STEPS = f"letterbox {SIDE} {SIDE} 114;mean 0.5;std 0.25"


class TinyDetector(nn.Module):
    """For every place in five maps: the scores of the classes, the distances to the four sides of
    the box, and how central the place is."""

    def __init__(self, classes=2, c=24):
        super().__init__()
        parts, n = [], 3
        for stride in (2, 2, 2, 1, 1):
            parts += [nn.Conv2d(n, c, 3, stride, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            n = c
        self.body = nn.Sequential(*parts)
        self.scores, self.sides, self.middle = (nn.Conv2d(c, k, 3, 1, 1) for k in (classes, 4, 1))
        nn.init.constant_(self.scores.bias, -4.6)
        nn.init.constant_(self.sides.bias, 1.0)
        self.shrink = nn.AvgPool2d(2)

    def forward(self, x):
        x, rows = self.body(x), []
        for level in range(5):
            x = self.shrink(x) if level else x
            y = torch.cat([self.scores(x), self.sides(x).relu(), self.middle(x)], 1)
            rows.append(y.flatten(2).transpose(1, 2))
        return torch.cat(rows, 1)


def main(folder: str, out: str) -> None:
    import vein

    data = vein.CocoObjects(Path(folder) / "labels.json", Path(folder) / "photos")
    torch.manual_seed(1)
    vein.export(TinyDetector(len(data.classes)), (3, SIDE, SIDE), out, preprocess=STEPS, postprocess="fcos", labels=data.classes)
    loader = vein.DataLoader(data, (SIDE, SIDE), STEPS, batch_size=8, seed=1)
    with vein.Trainer(out, clip=10.0) as trainer:
        losses = trainer.fit(loader, epochs=80, rate=1e-2)
        trainer.save(out)
    print(f"loss {losses[0]:.2f} to {losses[-1]:.2f}, wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python examples/detector.py FOLDER OUT")
    main(*sys.argv[1:])
