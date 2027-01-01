# SPDX-License-Identifier: MIT
"""Batch augmentation for detector inputs."""
import numpy as np


def _check(images, targets, count):
    if (images.ndim != 4 or images.dtype != np.float32 or len(images) != count
            or len(targets) != count or min(images.shape) < 1):
        raise ValueError(f"expected {count} float32 NHWC images and object lists")
    if any(t.ndim != 2 or t.shape[1] != 5 for t in targets):
        raise ValueError("expected x0 y0 x1 y1 class targets")


def mixup(images, targets, share=0.5):
    """Blend two prepared detection images and return image, boxes and per-box weights."""
    _check(images, targets, 2)
    if not 0 <= share <= 1:
        raise ValueError("share must be between zero and one")
    weights = np.repeat(np.array([share, 1 - share], np.float32), [len(t) for t in targets])
    return images[0] * share + images[1] * (1 - share), np.concatenate(targets), weights


def mosaic(images, targets, center=None, least=0.0):
    """Crop four prepared images into a single image with clipped detection labels."""
    _check(images, targets, 4)
    _, h, w, _ = images.shape
    x, y = center if center is not None else (w // 2, h // 2)
    if not 0 <= x <= w or not 0 <= y <= h or not 0 <= least <= 1:
        raise ValueError("invalid center or visibility fraction")
    out = np.empty_like(images[0])
    rows = []
    for i, target in enumerate(targets):
        x0, x1, dx = (x, w, x) if i % 2 else (0, x, x - w)
        y0, y1, dy = (y, h, y) if i // 2 else (0, y, y - h)
        out[y0:y1, x0:x1] = images[i, y0-dy:y1-dy, x0-dx:x1-dx]
        t = target.astype(np.float32, copy=True)
        area = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
        t[:, [0, 2]] = np.clip(t[:, [0, 2]] + dx, x0, x1)
        t[:, [1, 3]] = np.clip(t[:, [1, 3]] + dy, y0, y1)
        visible = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
        rows.append(t[(visible > 0) & (visible >= area * least)])
    return out, np.concatenate(rows)
