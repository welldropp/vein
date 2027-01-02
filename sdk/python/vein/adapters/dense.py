# SPDX-License-Identifier: MIT
"""Instance masks and keypoints in image coordinates."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DenseTarget:
    task: str
    height: int
    width: int
    objects: np.ndarray
    annotations: tuple

    def prepare(self, size, rows, keep):
        """Decode only the current sample, keeping instance order after clipping."""
        h, w = size
        selected = [ann for ann, take in zip(self.annotations, keep) if take]
        result = {"boxes": rows[keep, :4], "labels": rows[keep, 4].astype(np.int64)}
        if self.task == "pose":
            count = len(self.annotations[0].keypoints) if self.annotations else 0
            points = np.array([a.keypoints for a in selected], np.float32).reshape(len(selected), count, 3)
            points[..., :2] *= (w / self.width, h / self.height)
            result["keypoints"] = points
        else:
            from lofop.data.masks import decode_rle, outline_rle

            masks = np.empty((len(selected), h, w), np.bool_)
            y = ((2 * np.arange(h) + 1) * self.height) // (2 * h)
            x = ((2 * np.arange(w) + 1) * self.width) // (2 * w)
            for i, ann in enumerate(selected):
                mask = decode_rle(outline_rle(ann, self.height, self.width))
                if mask.shape != (self.height, self.width):
                    raise ValueError("mask size does not match the image")
                masks[i] = mask[np.ix_(y, x)]
            result["masks"] = masks
        return result


def dense_target(task, sample, objects, annotations):
    if min(sample.height, sample.width) <= 0:
        raise ValueError("invalid image dimensions")
    for ann in annotations:
        if task == "pose":
            points = np.asarray(ann.keypoints, dtype=np.float32)
            if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                    or len(points) != len(annotations[0].keypoints) or not np.isfinite(points).all()
                    or not np.isin(points[:, 2], (0, 1, 2)).all()):
                raise ValueError("expected consistent x, y, visibility keypoints")
        elif not ann.segmentation and not ann.mask_rle:
            raise ValueError("missing instance segmentation")
    return DenseTarget(task, sample.height, sample.width, objects, tuple(annotations))


@dataclass(frozen=True)
class SemanticTarget:
    path: object

    def prepare(self, size, rows, keep):
        """Read class IDs directly, including paletted PNGs and 16-bit labels."""
        from PIL import Image

        with Image.open(self.path) as image:
            if image.mode not in ("1", "L", "P", "I", "I;16"):
                raise ValueError("expected a single-channel label mask")
            return {"mask": np.asarray(image.resize((size[1], size[0]), Image.Resampling.NEAREST),
                                       dtype=np.int64)}
