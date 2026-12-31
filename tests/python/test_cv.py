"""vein.cv against OpenCV and torchvision, on random pictures, flat pictures and awkward sizes."""
import ctypes as ct
import sys

import cv2
import numpy as np
import pytest
import torch
from conftest import blood
from torchvision.ops import nms

U8, U32, F32, F64, U64 = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.uint8, np.uint32, np.float32, np.float64, np.uint64))
u32, size = ct.c_uint32, ct.c_size_t
SIZES = [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5), (4, 4), (5, 3), (17, 31), (64, 64), (121, 83), (640, 480)]


@pytest.fixture(scope="session")
def probe(tmp_path_factory):
    path = tmp_path_factory.mktemp("probe") / ("p.dylib" if sys.platform == "darwin" else "p.so")
    blood("probe", "--emit", "cdylib", "-o", path)
    c = ct.CDLL(str(path))
    c.probe_gray.argtypes = [U8, size, u32, u32, u32, U8, size]
    c.probe_op.argtypes = [u32, U8, size, u32, u32, u32, F64, size, U8, size]
    c.probe_labels.argtypes, c.probe_labels.restype = [U8, size, u32, u32, u32, U32, size, F64, size], ct.c_int64
    c.probe_matrix.argtypes = [F64, size, F64, size]
    c.probe_nms.argtypes, c.probe_nms.restype = [F32, size, F32, size, ct.c_float, U64, size], ct.c_int64
    c.probe_edges_ns.argtypes, c.probe_edges_ns.restype = [U8, size, u32, u32, u32], ct.c_uint64
    return c


@pytest.fixture(autouse=True)
def own_code():
    """OpenCV's own code is the reference. Intel's IPP, used by x86 builds, rounds some warps differently."""
    cv2.ipp.setUseIPP(False)
    yield
    cv2.ipp.setUseIPP(True)


def pictures(w, h, channels):
    shape = (h, w, channels) if channels > 1 else (h, w)
    rng = np.random.default_rng(w * 1000 + h)
    yield rng.integers(0, 256, shape, np.uint8)
    yield rng.integers(0, 2, shape, np.uint8) * 255  # extremes, where rounding and clamping show
    yield np.full(shape, 255, np.uint8)


BLUR, SOBEL, MEDIAN, CANNY, ERODE, DILATE, THRESHOLD, EQUALIZE, OTSU, WARP = range(10)


def run(probe, op, im, *settings, shape=None):
    h, w = im.shape[:2]
    out = np.zeros(im.shape if shape is None else shape, np.uint8)
    a = np.array([*settings, 0], np.float64)
    assert probe.probe_op(op, im, im.size, w, h, im.size // (w * h), a, a.size, out, out.size) == 1
    return out


def refused(probe, op, im, *settings):
    a, out = np.array([*settings, 0], np.float64), np.zeros_like(im)
    return probe.probe_op(op, im, im.size, im.shape[1], im.shape[0], im.size // (im.shape[0] * im.shape[1]), a, a.size, out, out.size) == -1


def smooth(w, h):
    """Soft shapes: edge detectors do little on pure noise."""
    im = np.random.default_rng(w + h).integers(0, 256, (h, w), np.uint8)
    return cv2.normalize(cv2.GaussianBlur(im, (0, 0), 2.5), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8).reshape(h, w)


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
def test_blur(probe, w, h):
    for c in (1, 3, 4):
        for im in pictures(w, h, c):
            for n, sigma in [(1, 0), (3, 0), (5, 0), (7, 0), (9, 0), (3, 0.6), (5, 1.7), (5, 1.1), (15, 3), (31, 5.5)]:
                want = cv2.GaussianBlur(im, (n, n), sigma, borderType=cv2.BORDER_REFLECT_101)
                assert np.array_equal(run(probe, BLUR, im, n, sigma), want.reshape(im.shape)), (c, n, sigma)


@pytest.mark.parametrize("w,h", SIZES)
def test_sobel(probe, w, h):
    for im in [*pictures(w, h, 1), smooth(w, h)]:
        assert np.array_equal(run(probe, SOBEL, im), edges(im))


@pytest.mark.parametrize("w,h", SIZES)
def test_median(probe, w, h):
    for c in (1, 3, 4):
        for im in pictures(w, h, c):
            for n in (3, 5):
                assert np.array_equal(run(probe, MEDIAN, im, n), cv2.medianBlur(im, n).reshape(im.shape)), (c, n)


@pytest.mark.parametrize("w,h", SIZES)
def test_canny(probe, w, h):
    for im in [*pictures(w, h, 1), smooth(w, h)]:
        for low, high in [(50, 150), (150, 50), (0, 0), (20, 30), (300, 700), (100, 100)]:
            assert np.array_equal(run(probe, CANNY, im, low, high), cv2.Canny(im, low, high)), (low, high)


@pytest.mark.parametrize("w,h", SIZES)
def test_erode_and_dilate(probe, w, h):
    for c in (1, 3, 4):
        for im in pictures(w, h, c):
            for kw, kh in [(1, 1), (3, 3), (5, 3), (2, 2), (4, 7), (1, 9), (21, 1)]:
                shape = np.ones((kh, kw), np.uint8)
                assert np.array_equal(run(probe, ERODE, im, kw, kh), cv2.erode(im, shape).reshape(im.shape)), (c, kw, kh)
                assert np.array_equal(run(probe, DILATE, im, kw, kh), cv2.dilate(im, shape).reshape(im.shape)), (c, kw, kh)


@pytest.mark.parametrize("w,h", SIZES)
def test_threshold_and_equalize(probe, w, h):
    kinds = [cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV, cv2.THRESH_TRUNC, cv2.THRESH_TOZERO, cv2.THRESH_TOZERO_INV]
    for im in [*pictures(w, h, 1), np.zeros((h, w), np.uint8), smooth(w, h)]:
        for limit in (0, 100, 254, 255):
            for i, kind in enumerate(kinds):
                assert np.array_equal(run(probe, THRESHOLD, im, limit, i), cv2.threshold(im, limit, 255, kind)[1])
        assert np.array_equal(run(probe, EQUALIZE, im), cv2.equalizeHist(im))
        assert run(probe, OTSU, im, shape=(1, 1))[0, 0] == cv2.threshold(im, 0, 255, cv2.THRESH_OTSU)[0]


@pytest.mark.parametrize("w,h", SIZES)
@pytest.mark.parametrize("diagonal", [0, 1])
def test_labels(probe, w, h, diagonal):
    rng = np.random.default_rng(w * h)
    for density in (0, 0.2, 0.45, 0.6, 1):
        im = (rng.random((h, w)) < density).astype(np.uint8) * 7
        # CCL_WU numbers regions by their first pixel; OpenCV's other algorithms use another order.
        n, want, stats, centres = cv2.connectedComponentsWithStatsWithAlgorithm(im, 8 if diagonal else 4, cv2.CV_32S, cv2.CCL_WU)
        got, about = np.zeros((h, w), np.uint32), np.zeros((w * h, 7))
        assert probe.probe_labels(im, im.size, w, h, diagonal, got, got.size, about, about.size) == n - 1
        assert np.array_equal(got, want)
        assert np.array_equal(about[: n - 1, :5], stats[1:])
        assert np.allclose(about[: n - 1, 5:], centres[1:], rtol=0, atol=1e-9)


@pytest.mark.parametrize("w,h", SIZES)
def test_warps(probe, w, h):
    rng = np.random.default_rng(w * 7 + h)
    maps = [np.eye(3), np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]]), np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])]
    for i in range(12):
        m = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(0.4, 2)), [0, 0, 1]])
        m[:2, 2] += rng.uniform(-3, 3, 2)
        if i % 2:
            m[2, :2] = rng.uniform(-0.002, 0.002, 2)
        maps.append(m)
    for c in (1, 3, 4):
        im = next(pictures(w, h, c))
        for m in maps:
            for how, flag in [(0, cv2.INTER_NEAREST), (1, cv2.INTER_LINEAR)]:
                for fill in (0, 114):
                    flags, W, H = flag | cv2.WARP_INVERSE_MAP, w + 3, max(1, h - 2)
                    more = dict(flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 4)
                    flat = m[2, 0] == m[2, 1] == 0
                    want = cv2.warpAffine(im, m[:2], (W, H), **more) if flat else cv2.warpPerspective(im, m, (W, H), **more)
                    got = run(probe, WARP, im, *m.ravel(), W, H, how, fill, shape=want.shape)
                    assert np.array_equal(got, want), (c, how, fill, flat, m, np.abs(got.astype(int) - want).max())


def test_matrices(probe):
    def ask(*a):
        a, out = np.array(a, np.float64), np.empty(9)
        return out.reshape(3, 3) if probe.probe_matrix(a, a.size, out, 9) == 1 else None

    rng = np.random.default_rng(5)
    for _ in range(50):
        cx, cy, angle, scale = rng.uniform(-300, 300, 4) * (1, 1, 1, 0.01)
        cx, cy = map(float, np.float32((cx, cy)))  # OpenCV takes the centre as f32
        assert np.allclose(ask(cx, cy, angle, scale)[:2], cv2.getRotationMatrix2D((cx, cy), angle, scale), rtol=0, atol=1e-9)
        m = rng.normal(size=(3, 3))
        assert np.allclose(ask(*m.ravel()) @ m, np.eye(3), atol=1e-9)
        a = np.array([[0, 0], [100, 0], [100, 80], [0, 80]]) + rng.uniform(-15, 15, (4, 2))
        b = np.array([[0, 0], [64, 0], [64, 64], [0, 64]]) + rng.uniform(-9, 9, (4, 2))
        want = cv2.getPerspectiveTransform(a.astype(np.float32), b.astype(np.float32), solveMethod=cv2.DECOMP_SVD)
        got = ask(*a.astype(np.float32).ravel(), *b.astype(np.float32).ravel())
        assert np.allclose(got, want, rtol=1e-6, atol=1e-6)
    assert ask(1, 2, 3, 2, 4, 6, 0, 0, 1) is None
    assert ask(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 0, 1, 1, 0, 1) is None


def test_bad_settings_are_refused(probe):
    im = np.zeros((9, 9), np.uint8)
    for op, *settings in [(BLUR, 4, 0), (BLUR, 257, 0), (BLUR, 5, -1), (BLUR, 5, float("nan")), (MEDIAN, 7), (ERODE, 0, 3), (DILATE, 3, 256)]:
        assert refused(probe, op, im, *settings), (op, settings)
    for op in (SOBEL, CANNY, EQUALIZE, OTSU):
        assert refused(probe, op, np.zeros((9, 9, 3), np.uint8), 1, 2)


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
    cv2.ipp.setUseIPP(True)  # OpenCV at its fastest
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
