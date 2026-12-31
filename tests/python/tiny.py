# SPDX-License-Identifier: MIT
"""Scenes with two kinds of objects, for the detector of examples/detector.py to learn during the tests."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2] / "examples"))
from detector import SIDE, STEPS, TinyDetector  # noqa: E402, F401

EPOCHS = 150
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
