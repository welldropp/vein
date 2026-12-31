"""vein.cv against OpenCV and torchvision, on random pictures, flat pictures and awkward sizes."""
import ctypes as ct
import sys

import cv2
import numpy as np
import pytest
import torch
from conftest import blood
from torchvision.ops import nms

U8, F32, U64 = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.uint8, np.float32, np.uint64))
u32, size = ct.c_uint32, ct.c_size_t
SIZES = [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5), (4, 4), (5, 3), (17, 31), (64, 64), (121, 83), (640, 480)]


@pytest.fixture(scope="session")
def probe(tmp_path_factory):
    path = tmp_path_factory.mktemp("probe") / ("p.dylib" if sys.platform == "darwin" else "p.so")
    blood("probe", "--emit", "cdylib", "-o", path)
    c = ct.CDLL(str(path))
    c.probe_gray.argtypes = [U8, size, u32, u32, u32, U8, size]
    c.probe_blur5.argtypes = c.probe_sobel.argtypes = [U8, size, u32, u32, U8, size]
    c.probe_nms.argtypes, c.probe_nms.restype = [F32, size, F32, size, ct.c_float, U64, size], ct.c_int64
    c.probe_edges_ns.argtypes, c.probe_edges_ns.restype = [U8, size, u32, u32, u32], ct.c_uint64
    return c


def pictures(w, h, channels):
    shape = (h, w, channels) if channels > 1 else (h, w)
    rng = np.random.default_rng(w * 1000 + h)
    yield rng.integers(0, 256, shape, np.uint8)
    yield rng.integers(0, 2, shape, np.uint8) * 255  # extremes, where rounding and clamping show
    yield np.full(shape, 255, np.uint8)


def edges(blurred):
    dx = cv2.Sobel(blurred, cv2.CV_16S, 1, 0).astype(int)
    dy = cv2.Sobel(blurred, cv2.CV_16S, 0, 1).astype(int)
    return np.minimum(np.abs(dx) + np.abs(dy), 255).astype(np.uint8)


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("c,code", [(3, cv2.COLOR_RGB2GRAY), (4, cv2.COLOR_RGBA2GRAY)])
def test_gray(probe, w, h, c, code):
    for im in pictures(w, h, c):
        out = np.empty((h, w), np.uint8)
        assert probe.probe_gray(im, im.size, w, h, c, out, out.size) == 1
        assert np.array_equal(out, cv2.cvtColor(im, code))


@pytest.mark.parametrize("w,h", SIZES)
def test_blur_and_sobel(probe, w, h):
    for im in pictures(w, h, 1):
        out = np.empty((h, w), np.uint8)
        assert probe.probe_blur5(im, im.size, w, h, out, out.size) == 1
        assert np.array_equal(out, cv2.GaussianBlur(im, (5, 5), 0, borderType=cv2.BORDER_REFLECT_101))
        assert probe.probe_sobel(im, im.size, w, h, out, out.size) == 1
        assert np.array_equal(out, edges(im))


@pytest.mark.parametrize("n", [0, 1, 2, 50, 1000])
@pytest.mark.parametrize("threshold", [0.0, 0.45, 0.7, 1.0])
def test_nms(probe, n, threshold):
    rng = np.random.default_rng(n)
    corner = rng.uniform(0, 100, (n, 2))
    boxes = np.hstack([corner, corner + rng.uniform(0, 40, (n, 2))]).astype(np.float32)
    scores = rng.permutation(n).astype(np.float32) / max(n, 1)  # distinct: tie order is our own rule
    keep = np.empty(n, np.uint64)
    k = probe.probe_nms(boxes, boxes.size, scores, n, threshold, keep, n)
    assert keep[:k].tolist() == nms(torch.tensor(boxes), torch.tensor(scores), threshold).tolist()


def test_report_speed(probe, capsys):
    """Prints timings; it never fails on speed, because shared machines are noisy."""
    import time

    cv2.setNumThreads(1)
    im = next(pictures(1280, 720, 3))
    ours = probe.probe_edges_ns(im, im.size, 1280, 720, 40) / 1e6
    best = 1e9
    for _ in range(40):
        t = time.perf_counter()
        b = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        dx, dy = cv2.Sobel(b, cv2.CV_16S, 1, 0), cv2.Sobel(b, cv2.CV_16S, 0, 1)
        cv2.add(cv2.convertScaleAbs(dx), cv2.convertScaleAbs(dy))
        best = min(best, time.perf_counter() - t)
    with capsys.disabled():
        print(f"\nedges, 1280x720, one thread: vein.cv {ours:.2f} ms, OpenCV {best * 1e3:.2f} ms")
