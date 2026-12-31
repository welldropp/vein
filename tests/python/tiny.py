# SPDX-License-Identifier: MIT
"""Scenes with two kinds of objects, and a detector small enough to learn them during the tests."""
import io

import numpy as np
import torch
from PIL import Image
from torch import nn

SIDE = 128
EPOCHS = 150
STEPS = f"letterbox {SIDE} {SIDE} 114;mean 0.5;std 0.25"
KINDS = ["box", "bar"]


def scene(seed=0, w=160, h=120):
    """A noisy picture with a red box and a blue bar, and their rows of x0 y0 x1 y1 class."""
    rng = np.random.default_rng(seed)
    rgb = rng.integers(90, 130, (h, w, 3), np.uint8)
    rows = []
    for c, (bw, bh, colour) in enumerate([(40, 36, (230, 40, 30)), (56, 22, (30, 60, 230))]):
        x = int(rng.integers(0, w // 2 - bw // 2)) + c * 20
        y = 8 + c * 60 + int(rng.integers(0, 20))
        rgb[y:y + bh, x:x + bw] = colour
        rows.append((x, y, x + bw, y + bh, c))
    return rgb, np.array(rows, np.float32)


def png(rgb):
    f = io.BytesIO()
    Image.fromarray(rgb).save(f, "PNG")
    return f.getvalue()


class TinyDetector(nn.Module):
    """The output of an FCOS network, from one small map that is halved four times."""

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
