# SPDX-License-Identifier: MIT
"""Load compatible vision models and decode query-based detection outputs."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from ..bridge import library


class Adapter:
    """Convert a compatible model into a Vein model.

    A LOFOP model may supply its public export_module() interface. A PyTorch
    module can also be supplied directly. Export requires PyTorch and safetensors.
    """

    @staticmethod
    def from_lofop(model, input_shape=None, *, path=None, device="auto", lib=None, backend=None, **notes):
        """Load an exported Model, or select the Python pipeline with backend="vein".

        The pipeline accepts NCHW batches and uses PyTorch alongside Vein.
        It cannot be saved as a standalone model.

        A contiguous float32 NHWC input can subsequently be used without a
        Python-side copy. Unsupported models raise an error.
        """
        if device not in ("auto", "edge", "gpu"):
            raise ValueError("device must be auto, edge or gpu")
        if device == "gpu":
            raise RuntimeError("GPU execution is unavailable")
        native = lib or library()
        if backend is not None:
            if backend != "vein" or path is not None or notes:
                raise ValueError("pipeline mode requires backend='vein' and no export settings")
            if input_shape is None or len(input_shape) != 3 or any(not isinstance(x, int) or x <= 0 for x in input_shape):
                raise ValueError("expected positive CHW dimensions")
            from .pipeline import Pipeline, prediction_module

            return Pipeline(prediction_module(model), input_shape, native)
        if isinstance(model, (str, os.PathLike)):
            if notes:
                raise ValueError("export settings require a Python model")
            from ..train import convert

            loaded = native.load(model, device=device)
            if input_shape is not None and tuple(input_shape) != (loaded.input_shape[2], *loaded.input_shape[:2]):
                loaded.close()
                raise ValueError("input shape does not match the model file")
            if path is not None:
                try:
                    convert(model, path, lib=native)
                except BaseException:
                    loaded.close()
                    raise
            return loaded
        from torch import nn
        from ..export_fx import export_model
        from ..train import reference

        if input_shape is None or len(input_shape) != 3 or any(not isinstance(x, int) or x <= 0 for x in input_shape):
            raise ValueError("input_shape must contain three positive CHW dimensions")
        if not isinstance(model, nn.Module):
            method = getattr(model, "export_module", None)
            if callable(method):
                model = method()
            else:
                model = getattr(model, "model", None)
        if not isinstance(model, nn.Module):
            raise TypeError("export_module() must return a PyTorch module")
        # Publish the exported file only after it has been accepted by the runtime.
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "model.safetensors"
            try:
                if type(model).__module__ == "torchvision.models.detection.fcos" and type(model).__name__ == "FCOS":
                    from safetensors import safe_open
                    from safetensors.torch import save_file

                    if notes.keys() - {"preprocess", "postprocess", "labels"}:
                        raise ValueError("unsupported FCOS export settings")
                    channels, height, width = input_shape
                    if channels != 3 or height % 128 or width % 128:
                        raise ValueError("FCOS requires RGB dimensions divisible by 128")
                    classes = model.head.classification_head.num_classes
                    state = model.state_dict()
                    for family in ("fcos_resnet18", "fcos_resnet50"):
                        file.write_bytes(reference(family, classes, (height, width), lib=native))
                        with safe_open(file, "pt") as saved:
                            names = set(saved.keys())
                            valid = names <= state.keys() and all(tuple(saved.get_slice(k).get_shape()) == tuple(state[k].shape) for k in names)
                            if valid:
                                metadata = saved.metadata()
                        if valid:
                            break
                    else:
                        raise ValueError("unsupported FCOS model")
                    if any(k not in names and not k.endswith("num_batches_tracked") for k in state):
                        raise ValueError("unsupported FCOS model")
                    for name, key in (("preprocess", "vein.pre"), ("postprocess", "vein.post"), ("labels", "vein.labels")):
                        if notes.get(name) is not None:
                            metadata[key] = "\n".join(notes[name]) if name == "labels" else notes[name]
                    save_file({k: state[k].detach().cpu().contiguous() for k in names}, file, metadata=metadata)
                else:
                    export_model(model, tuple(input_shape), file, **notes)
                loaded = native.load(file, device=device)
            except (ValueError, RuntimeError, NotImplementedError):
                raise ValueError("This model cannot be exported to Vein") from None
            if path is not None:
                try:
                    Path(path).write_bytes(file.read_bytes())
                except BaseException:
                    loaded.close()
                    raise
        return loaded


def decode_queries(logits, boxes, *, size, top_k=300, min_score=0.0, activation="sigmoid", background=None):
    """Decode one image's query scores and normalized cxcywh boxes.

    Returns float32 rows x0, y0, x1, y1, score, class. Sigmoid selects
    query/class pairs. Softmax selects one class per query and excludes the
    specified background index. The coordinates are clipped to image bounds.
    No suppression is performed.
    """
    rows, _ = _select(logits, boxes, size, top_k, min_score, activation, background)
    return rows


def _select(logits, boxes, size, top_k, min_score, activation, background):
    logits = np.asarray(logits, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    if logits.ndim != 2 or logits.shape[1] == 0 or boxes.shape != (logits.shape[0], 4):
        raise ValueError("expected (queries, classes) scores and (queries, 4) boxes")
    if not np.isfinite(logits).all() or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < 0):
        raise ValueError("invalid query outputs")
    h, w = size
    if h <= 0 or w <= 0 or not isinstance(top_k, int) or top_k < 0 or not 0 <= min_score <= 1:
        raise ValueError("invalid detection settings")
    if activation in ("sigmoid", "probabilities"):
        if background is not None:
            raise ValueError("background is only valid with softmax")
        if activation == "probabilities":
            if np.any((logits < 0) | (logits > 1)):
                raise ValueError("probabilities must be in [0, 1]")
            scores = logits.reshape(-1)
        else:
            scores = np.exp(-np.logaddexp(0, -logits)).reshape(-1)
        order = np.argsort(-scores, kind="stable")[:top_k]
        query, classes = np.divmod(order, logits.shape[1])
        selected = scores[order]
    elif activation == "softmax":
        n = logits.shape[1]
        if background is None or not 0 <= background < n or n < 2:
            raise ValueError("softmax needs a valid background class")
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[:, background] = -1
        cls = probs.argmax(axis=1)
        scores = probs[np.arange(len(cls)), cls]
        query = np.argsort(-scores, kind="stable")[:top_k]
        classes, selected = cls[query], scores[query]
    else:
        raise ValueError("expected sigmoid, probabilities or softmax")
    keep = selected >= min_score
    b = boxes[query[keep]]
    corners = np.concatenate((b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2), axis=1)
    corners = np.clip(corners, 0, 1) * np.array([w, h, w, h], dtype=np.float32)
    rows = np.column_stack((corners, selected[keep], classes[keep])).astype(np.float32, copy=False)
    return rows, query[keep]


def decode_instances(logits, boxes, *, size, masks=None, keypoints=None, top_k=300,
                     min_score=0.0, activation="sigmoid", background=None):
    """Select query predictions for one image, preserving mask and keypoint coordinates.

    Boxes are normalized cxcywh. Extra outputs have one entry per query.
    Masks are returned at their original resolution without thresholding.
    """
    rows, indices = _select(logits, boxes, size, top_k, min_score, activation, background)
    result = {"boxes": rows[:, :4], "scores": rows[:, 4], "labels": rows[:, 5].astype(np.int64)}
    for name, value in (("masks", masks), ("keypoints", keypoints)):
        if value is None:
            continue
        array = np.asarray(value)
        if array.ndim != 3 or len(array) != len(boxes) or not np.isfinite(array).all():
            raise ValueError(f"invalid {name} for query outputs")
        if name == "keypoints" and array.shape[-1] not in (2, 3):
            raise ValueError("keypoints require x, y and optional confidence")
        result[name] = array[indices]
    return result
