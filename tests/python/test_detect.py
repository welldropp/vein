"""Detection and tracking against torchvision, pycocotools, OpenCV and exhaustive search."""
import contextlib
import ctypes as ct
import io
import itertools

import cv2
import numpy as np
import pytest
import torch
from test_cv import F32, F64, U32, U64, probe  # noqa: F401
from torchvision import ops


@pytest.fixture
def cv(probe):  # noqa: F811
    size, f, d, u = ct.c_size_t, ct.c_float, ct.c_double, ct.c_uint32
    probe.probe_overlap.argtypes = [F32, size, F32, size, u, F32, size]
    probe.probe_suppress.argtypes = [F32, size, F32, size, U32, size, f, f, f, U64, size]
    probe.probe_decode.argtypes = [F32, size, F32, size, u, u, f, u, f, F32, size]
    probe.probe_score.argtypes = [F64, size, F64, size, F64, size]
    probe.probe_kalman.argtypes = [F64, size, d, d, d, d, F64, size]
    probe.probe_assign.argtypes = [F64, size, u, u, U64, size]
    probe.probe_track.argtypes = [F32, size, U32, size, F64, size]
    for name in ("suppress", "decode", "track"):
        getattr(probe, "probe_" + name).restype = ct.c_int64
    return probe


def some_boxes(rng, n, spread=100.0):
    corner = rng.uniform(0, spread, (n, 2))
    return np.hstack([corner, corner + rng.uniform(0.5, 40, (n, 2))]).astype(np.float32)


def test_overlap_measures(cv):
    rng = np.random.default_rng(1)
    a, b = some_boxes(rng, 3000), some_boxes(rng, 3000)
    b[:100] = a[:100]  # the same box
    b[100:200] = a[100:200] + 500  # far apart
    for i, name in enumerate(["box_iou", "generalized_box_iou", "distance_box_iou", "complete_box_iou"]):
        got = np.empty(3000, np.float32)
        cv.probe_overlap(a, a.size, b, b.size, i, got, got.size)
        want = getattr(ops, name)(torch.tensor(a[:, None]).reshape(-1, 4), torch.tensor(b)).diagonal().numpy()
        assert np.abs(got - want).max() < 1e-5, name


def test_overlap_of_empty_boxes_is_a_number(cv):
    flat = np.array([[5, 5, 5, 5], [0, 0, 9, 0], [1, 1, 3, 3]], np.float32)
    a, b = np.repeat(flat, 3, 0), np.tile(flat, (3, 1))
    for kind in range(4):
        got = np.empty(9, np.float32)
        cv.probe_overlap(a, a.size, b, b.size, kind, got, 9)
        assert np.isfinite(got).all()


def suppress(cv, boxes, scores, classes, threshold=0.0, sigma=-1.0, lowest=0.0):
    keep, scores = np.empty(len(boxes), np.uint64), scores.copy()
    n = cv.probe_suppress(boxes, boxes.size, scores, len(scores), classes, len(classes), threshold, sigma, lowest, keep, len(keep))
    return keep[:n].astype(int).tolist(), scores


@pytest.mark.parametrize("n", [0, 1, 50, 800])
def test_nms_by_class(cv, n):
    rng = np.random.default_rng(n)
    boxes, scores = some_boxes(rng, n), (rng.permutation(n) / max(n, 1)).astype(np.float32)
    classes = rng.integers(0, 5, n).astype(np.uint32)
    for threshold in (0.3, 0.5, 0.7):
        want = [i for i in torch.argsort(torch.tensor(scores), descending=True).tolist()]
        kept = set()
        for c in range(5):
            at = np.flatnonzero(classes == c)
            kept |= set(at[ops.nms(torch.tensor(boxes[at]), torch.tensor(scores[at]), threshold).numpy()].tolist())
        assert suppress(cv, boxes, scores, classes, threshold)[0] == [i for i in want if i in kept]


@pytest.mark.parametrize("threshold,sigma", [(0.3, 0.0), (0.0, 0.5), (0.0, 0.1)])
def test_soft_nms_follows_the_paper(cv, threshold, sigma):
    for n in (0, 1, 30, 200):
        rng = np.random.default_rng(n)
        boxes, scores = some_boxes(rng, n), rng.uniform(0, 1, n).astype(np.float32)
        s, left, want = scores.copy(), set(range(n)), []
        o = ops.box_iou(torch.tensor(boxes), torch.tensor(boxes)).numpy()
        while left:
            m = max(left, key=lambda i: (s[i], -i))
            left.remove(m)
            if s[m] < 0.05:
                continue
            want.append(m)
            for i in left:
                s[i] *= np.exp(-o[m, i] ** 2 / sigma) if sigma else (1 - o[m, i] if o[m, i] > threshold else 1)
        got, after = suppress(cv, boxes, scores, np.zeros(n, np.uint32), threshold, sigma, 0.05)
        assert got == want
        assert np.allclose(after[want], s[want], rtol=0, atol=1e-5)


@pytest.mark.parametrize("bins", [1, 16])
def test_anchor_free_decoding(cv, bins):
    rng, w, h, k, stride = np.random.default_rng(bins), 13, 7, 5, 8
    sides = rng.normal(0, 2, (h * w, 4 * bins)).astype(np.float32)
    logits = rng.normal(-1, 2, (h * w, k)).astype(np.float32)
    out = np.empty((h * w, 6), np.float32)
    n = cv.probe_decode(sides, sides.size, logits, logits.size, w, h, stride, bins, 0.4, out, out.size)
    y, x = (g.reshape(-1, 1) for g in torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij"))
    d = torch.tensor(sides).double().reshape(-1, 4, bins)
    d = d[..., 0] if bins == 1 else (d.softmax(-1) * torch.arange(bins)).sum(-1)
    centre = torch.hstack([x, y])
    boxes = torch.hstack([centre - d[:, :2], centre + d[:, 2:]]) * stride
    score, cls = torch.tensor(logits).double().sigmoid().max(1)
    at = score > 0.4
    want = torch.hstack([boxes, score[:, None], cls[:, None]])[at].numpy()
    assert 0 < n == len(want)
    assert np.allclose(out[:n], want, rtol=0, atol=1e-5), np.abs(out[:n] - want).max()
    assert cv.probe_decode(sides, sides.size - 1, logits, logits.size, w, h, stride, bins, 0.4, out, out.size) == -1


def coco_stats(truths, guesses, images, classes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(
            images=[dict(id=i) for i in range(1, images + 1)], categories=[dict(id=c) for c in range(1, classes + 1)],
            annotations=[dict(id=i + 1, image_id=int(t[0]), category_id=int(t[1]), bbox=t[2:6].tolist(), area=t[6], iscrowd=int(t[7])) for i, t in enumerate(truths)],
        )
        gt.createIndex()
        found = gt.loadRes([dict(image_id=int(g[0]), category_id=int(g[1]), bbox=g[2:6].tolist(), score=g[6]) for g in guesses])
        e = COCOeval(gt, found, "bbox")
        e.evaluate(), e.accumulate(), e.summarize()
    return e.stats


@pytest.mark.parametrize("seed", range(12))
def test_map_equals_pycocotools(cv, seed):
    rng = np.random.default_rng(seed)
    images, classes = [(1, 1), (3, 2), (25, 6)][seed % 3]
    truths, guesses = [], []
    for image in range(1, images + 1):
        for _ in range(rng.integers(0, 12) if seed else 1):
            c, size = rng.integers(1, classes + 1), rng.uniform(4, [40, 200][seed % 2], 2)
            x, y = rng.uniform(0, 300, 2)
            truths.append([image, c, x, y, *size, size.prod() * rng.uniform(0.4, 1), rng.random() < 0.1])
            for _ in range(rng.integers(0, 4)):
                box = np.array([x, y, *size]) + rng.normal(0, 0.12, 4) * size.repeat(2)
                box[2:] = np.maximum(box[2:], 0)
                guesses.append([image, c if rng.random() < 0.9 else rng.integers(1, classes + 1), *box, round(rng.random(), 1 + seed % 2)])
        for _ in range(rng.integers(0, 130 if seed % 4 == 3 else 6)):  # false alarms; more than 100 test the limit
            guesses.append([image, rng.integers(1, classes + 1), *rng.uniform(0, 300, 2), *rng.uniform(1, 150, 2), rng.random()])
    if not truths or not guesses:
        truths.append([1, 1, 0, 0, 50, 50, 2500, 0])
        guesses.append([1, 1, 0, 0, 50, 40, 0.5])
    truths, guesses = np.array(truths, np.float64), np.array(guesses, np.float64)
    got = np.empty(12)
    cv.probe_score(truths, truths.size, guesses, guesses.size, got, 12)
    assert np.allclose(got, coco_stats(truths, guesses, images, classes), rtol=0, atol=1e-12)


def test_kalman_equals_opencv(cv):
    rng = np.random.default_rng(4)
    for spread, speed_spread, jolt in [(1, 10, 0.1), (0.3, 5, 2), (4, 1, 0.01)]:
        seen = np.cumsum(rng.normal(2, 1, 60))
        seen[rng.random(60) < 0.2] = np.nan
        got = np.empty((60, 5))
        cv.probe_kalman(seen, 60, 1.5, spread, speed_spread, jolt, got, got.size)
        k = cv2.KalmanFilter(2, 1, 0, cv2.CV_64F)
        k.transitionMatrix, k.measurementMatrix = np.array([[1.0, 1], [0, 1]]), np.array([[1.0, 0]])
        k.processNoiseCov = jolt**2 * np.array([[0.25, 0.5], [0.5, 1]])
        k.measurementNoiseCov, k.errorCovPost = np.array([[spread**2]], float), np.diag([spread**2, speed_spread**2]).astype(float)
        k.statePost = np.array([[1.5], [0]])
        for z, g in zip(seen, got):
            x, p = k.predict(), k.errorCovPre
            if z == z:
                x, p = k.correct(np.array([[z]])), k.errorCovPost
            assert np.allclose(g, [*x.ravel(), p[0, 0], p[0, 1], p[1, 1]], rtol=1e-9, atol=1e-9)


def test_assignment_is_optimal(cv):
    rng = np.random.default_rng(8)
    for t in range(300):
        m = int(rng.integers(1, 7))
        n = int(rng.integers(1, m + 1))
        cost = rng.normal(size=(n, m)) if t % 2 else rng.integers(-3, 3, (n, m)).astype(float)
        got = np.empty(n, np.uint64)
        assert cv.probe_assign(cost, cost.size, n, m, got, n) == 1
        assert len(set(got.tolist())) == n
        best = min(cost[np.arange(n), list(p)].sum() for p in itertools.permutations(range(m), n))
        assert abs(cost[np.arange(n), got.astype(int)].sum() - best) < 1e-9
    assert cv.probe_assign(np.zeros(6), 6, 3, 2, np.empty(3, np.uint64), 3) == -1
    assert cv.probe_assign(np.full(1, np.nan), 1, 1, 1, np.empty(1, np.uint64), 1) == -1


def test_tracks_keep_their_numbers(cv):
    """Six noisy objects, two of which cross, with 10% of the detections missing and shuffled order."""
    rng, frames = np.random.default_rng(2), 120
    start = np.array([[20, 20], [420, 60], [20, 200], [20, 300], [300, 300], [600, 20]], float)
    speed = np.array([[4, 0.6], [-4, 0.4], [3, 0], [2, 1], [0, -1], [-1, 3]])
    size = np.array([[40, 60], [44, 40], [30, 30], [60, 50], [40, 80], [50, 50]], float)
    boxes, counts, owner = [], [], []
    for f in range(frames):
        seen = [i for i in rng.permutation(6) if f < 5 or rng.random() > 0.1]
        for i in seen:
            c, s = start[i] + speed[i] * f + rng.normal(0, 1, 2), size[i] * rng.normal(1, 0.02, 2)
            boxes.append([*(c - s / 2), *(c + s / 2)])
        counts.append(len(seen))
        owner.append(seen)
    boxes, counts = np.array(boxes, np.float32), np.array(counts, np.uint32)
    out = np.empty((len(boxes) + 100, 6))
    n = cv.probe_track(boxes, boxes.size, counts, len(counts), out, out.size)
    assert n > 0.9 * (len(boxes) - 12)  # two frames pass before a track is sure
    names = {}
    for f, tid, x0, y0, x1, y1 in out[:n]:
        middle = np.array([x0 + x1, y0 + y1]) / 2
        gaps = np.linalg.norm(start + speed * f - middle, axis=1)
        assert gaps.min() < 6
        if np.sort(gaps)[1] > 20:  # skip the moment two objects share one place
            names.setdefault(int(tid), set()).add(int(gaps.argmin()))
    assert all(len(who) == 1 for who in names.values())
    assert len(names) == 6
