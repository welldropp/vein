"""Label files, masks and picture changes against pycocotools, torchvision, Pillow and Python's own readers."""
import csv
import ctypes as ct
import io
import json
import tarfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
from PIL import Image
from test_cv import F32, F64, U8, U64, probe  # noqa: F401
from torchvision import datasets, tv_tensors
from torchvision.transforms import v2
from torchvision.transforms import functional as F

pytestmark = pytest.mark.filterwarnings("ignore:__array__ implementation:DeprecationWarning")  # inside pycocotools
COCO, VOC, CSV, JSONL, YOLO, FOLDERS, TAR = range(7)
FLIP, FLIP_DOWN, CROP, RESIZE, COLOUR = range(5)


@pytest.fixture
def cv(probe):  # noqa: F811
    size, f, u = ct.c_size_t, ct.c_float, ct.c_uint32
    probe.probe_read.argtypes, probe.probe_read.restype = [u, U8, size, u, u, U8, size], ct.c_int64
    probe.probe_masks.argtypes, probe.probe_masks.restype = [U8, size, U8, size], ct.c_int64
    outs = [U8, size, U8, size, F32, size, U64, size]
    probe.probe_change.argtypes = [u, U8, size, U8, size, u, u, F32, size, F32, size, *outs]
    probe.probe_join.argtypes = [U8, size, U8, size, u, u, F32, size, f, u, u, u, u, f, *outs]
    probe.probe_prefetch.argtypes = [U8, size, U8, size, u, u, F64, size]
    return probe


def raw(cv, kind, file, w=1, h=1):
    file = np.frombuffer(file or b"\0", np.uint8)[: len(file)].copy()
    out = np.empty(1 << 22, np.uint8)
    n = cv.probe_read(kind, file, file.size, w, h, out, out.size)
    return n, out[: max(n, 0)].tobytes()


def read(cv, kind, file, w=1, h=1):
    n, text = raw(cv, kind, file, w, h)
    assert n >= 0, "refused"
    return [line.split("\t") for line in text.decode().split("\n")[:-1]]


def coco_file(rng, w=64, h=48, objects=40):
    """Random outlines, some with several parts, some leaving the picture, and one crowd."""
    kinds = [{"id": int(i), "name": f"kind {i}"} for i in rng.permutation([90, 3, 17, 1])]
    notes = []
    for i in range(objects):
        rings = [rng.uniform(-8, [w + 8, h + 8], (int(rng.integers(3, 9)), 2)).round(2).ravel().tolist() for _ in range(rng.integers(1, 3))]
        if i % 5 == 0:
            rings = [np.array(r).round().tolist() for r in rings]  # whole pixels
        box = rng.uniform(0, 30, 4).round(2).tolist()
        notes.append(dict(id=i + 1, image_id=7, category_id=int(rng.choice([90, 3, 17, 1])), bbox=box, area=box[2] * box[3], iscrowd=0, segmentation=rings))
    flat = (rng.random(w * h) < 0.3).astype(int)
    runs = np.diff(np.concatenate([[0], np.flatnonzero(np.diff(np.concatenate([[0], flat]))), [w * h]])).tolist()
    notes.append(dict(id=objects + 1, image_id=7, category_id=3, bbox=[0, 0, w, h], area=9.5, iscrowd=1, segmentation=dict(size=[h, w], counts=runs)))
    images = [dict(id=7, file_name="a é.jpg", width=w, height=h), dict(id=2, file_name="b.jpg", width=5, height=6)]
    return dict(images=images, annotations=notes, categories=kinds, info={"x": [1, {"y": None}]})


def coco_api(d):
    from pycocotools.coco import COCO as Api

    api = Api()
    api.dataset = d
    api.createIndex()
    return api


def test_coco_labels(cv):
    d = coco_file(np.random.default_rng(1))
    api = coco_api(d)
    got = read(cv, COCO, json.dumps(d).encode())
    kinds = sorted(api.getCatIds())
    assert [g[1] for g in got if g[0] == "N"] == [c["name"] for c in api.loadCats(kinds)]
    assert [g[1:] for g in got if g[0] == "S"] == [["a é.jpg", "7", "64", "48", "-1"], ["b.jpg", "2", "5", "6", "-1"]]
    notes = api.loadAnns(api.getAnnIds(imgIds=7))
    labels = [g for g in got if g[0] == "L"]
    assert len(labels) == len(notes) == 41
    for g, n in zip(labels, notes):
        x, y, w, h = n["bbox"]
        assert int(g[1]) == kinds.index(n["category_id"])
        assert np.array_equal(np.array(g[2:6], np.float32), np.array([x, y, x + w, y + h], np.float32))
        assert g[6] == str(bool(n["iscrowd"])).lower() and float(g[7]) == n["area"]


@pytest.mark.parametrize("w,h", [(64, 48), (1, 1), (1, 40), (40, 1), (33, 57)])
def test_masks_equal_pycocotools(cv, w, h):
    for seed in range(5):
        d = coco_file(np.random.default_rng(seed), w, h)
        api = coco_api(json.loads(json.dumps(d)))
        want = np.stack([api.annToMask(n) for n in api.loadAnns(api.getAnnIds(imgIds=7))])
        file = np.frombuffer(json.dumps(d).encode(), np.uint8).copy()
        got = np.empty(want.shape, np.uint8)
        assert cv.probe_masks(file, file.size, got.reshape(-1), got.size) == got.size
        assert np.array_equal(got, want), seed


def test_voc_labels(cv):
    rng = np.random.default_rng(2)
    root = ET.Element("annotation", verified="a > b")
    ET.SubElement(root, "filename").text = "a & b <1>.jpg"
    dims = ET.SubElement(root, "size")
    for k, v in dict(width=500, height=375, depth=3).items():
        ET.SubElement(dims, k).text = str(v)
    boxes, names = [], []
    for _ in range(30):
        o = ET.SubElement(root, "object")
        names.append(str(rng.choice(["dog", "cat", "tv & video"])))
        boxes.append(rng.uniform(1, 370, 4).round(int(rng.integers(0, 3))))
        boxes[-1] = np.concatenate([np.minimum(boxes[-1][:2], boxes[-1][2:]), np.maximum(boxes[-1][:2], boxes[-1][2:])])
        part = ET.SubElement(o, "part")  # its box must not be taken for the object's
        ET.SubElement(ET.SubElement(part, "bndbox"), "xmin").text = "1"
        ET.SubElement(o, "name").text = names[-1]
        b = ET.SubElement(o, "bndbox")
        for k in rng.permutation(4):
            ET.SubElement(b, ["xmin", "ymin", "xmax", "ymax"][k]).text = str(boxes[-1][k])
    ET.indent(root)
    got = read(cv, VOC, ET.tostring(root, xml_declaration=True, encoding="utf-8"))
    known = [g[1] for g in got if g[0] == "N"]
    assert known == list(dict.fromkeys(names))
    assert [g[1:5] for g in got if g[0] == "S"] == [["a & b <1>.jpg", "0", "500", "375"]]
    labels = [g for g in got if g[0] == "L"]
    assert [known[int(g[1])] for g in labels] == names
    assert np.array_equal(np.array([g[2:6] for g in labels], np.float32), np.array(boxes, np.float32))
    assert raw(cv, VOC, b'<!DOCTYPE a [<!ENTITY x "y">]><annotation>&x;</annotation>')[0] == -1


def test_csv_labels(cv):
    rng = np.random.default_rng(3)
    rows = [[str(rng.choice(['a.jpg', 'b, "c".jpg', "d\ne.jpg"])).replace("\n", " "), str(rng.choice(["x", "y,z", "é"])), *map(str, np.sort(rng.uniform(0, 99, (2, 2)), 0).round(3).ravel())] for _ in range(50)]
    f = io.StringIO()
    csv.writer(f).writerows([["file", "class", "x0", "y0", "x1", "y1"], *rows])
    got = read(cv, CSV, f.getvalue().encode())
    names, want, file, have = list(dict.fromkeys(r[1] for r in rows)), {}, None, {}
    for r in csv.reader(io.StringIO(f.getvalue())):
        if r[0] != "file":
            want.setdefault(r[0], []).append([names.index(r[1]), *np.array(r[2:], np.float32)])
    for g in got:
        if g[0] == "S":
            file = have.setdefault(g[1], [])
        if g[0] == "L":
            file.append([int(g[1]), *np.array(g[2:6], np.float32)])
    assert [g[1] for g in got if g[0] == "N"] == names and have == want and list(have) == list(want)


def test_json_lines(cv):
    rows = [{"file": 'a "1".jpg', "class": "é"}, {"boxes": [[1, 2, 3.25, 4], [0, 0, 1e2, 5]], "classes": ["b", "é"], "file": "c.jpg"}]
    got = read(cv, JSONL, "\n".join(map(json.dumps, rows)).encode())
    assert got == [["N", "é"], ["N", "b"], ["S", 'a "1".jpg', "0", "0", "0", "0"], ["S", "c.jpg", "1", "0", "0", "-1"], *[g for g in got if g[0] == "L"]]
    labels = [g for g in got if g[0] == "L"]
    assert [g[1] for g in labels] == ["1", "0"] and [list(map(float, g[2:6])) for g in labels] == rows[1]["boxes"]


def test_yolo_labels(cv):
    rng = np.random.default_rng(4)
    rows = np.hstack([rng.integers(0, 80, (200, 1)), rng.uniform(0, 1, (200, 4)).round(6)])
    text = "".join(f"{int(r[0])} {r[1]} {r[2]} {r[3]} {r[4]}\n" for r in rows)
    got = read(cv, YOLO, text.encode(), 640, 427)
    want = torch.tensor(rows[:, 1:]) * torch.tensor([640, 427, 640, 427])
    from torchvision.ops import box_convert

    want = box_convert(want, "cxcywh", "xyxy").float().numpy()
    assert [int(g[1]) for g in got] == rows[:, 0].astype(int).tolist()
    assert np.abs(np.array([g[2:6] for g in got], np.float32) - want).max() < 1e-4  # one step of f32 at 640 is 6e-5


def test_folders_match_imagefolder(cv, tmp_path):
    paths = ["dog/2.jpg", "cat/x/1.PNG", "cat/10.jpg", "cat/9.jpeg", "Ape/1.bmp", "dog/read.txt"]
    for p in paths:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).touch()
    want = datasets.ImageFolder(str(tmp_path))
    got = read(cv, FOLDERS, "\n".join(paths).encode())
    assert [g[1] for g in got if g[0] == "N"] == want.classes
    files = {(g[1], int(g[5])) for g in got if g[0] == "S"}
    assert files == {(str(p)[len(str(tmp_path)) + 1 :], c) for p, c in want.samples}


@pytest.mark.parametrize("form", [tarfile.USTAR_FORMAT, tarfile.GNU_FORMAT, tarfile.PAX_FORMAT])
def test_tar_shards(cv, form):
    rng, f = np.random.default_rng(5), io.BytesIO()
    long = "d" * 90 + "/" + "e" * 60 + "/001.seg.png"
    if form != tarfile.USTAR_FORMAT:
        long = "x" * 180 + "é/001.seg.png"
    with tarfile.open(fileobj=f, mode="w", format=form) as t:
        for name in ["000.jpg", "000.cls", "v1.2/001.jpg", long, "no_end", "empty.txt"]:
            data = rng.bytes(0 if name == "empty.txt" else int(rng.integers(1, 3000)))
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
            folder = tarfile.TarInfo(name + "_folder")
            folder.type = tarfile.DIRTYPE
            t.addfile(folder)
    file = f.getvalue()
    got = read(cv, TAR, file)
    with tarfile.open(fileobj=io.BytesIO(file)) as t:
        want = [m for m in t if m.isfile()]
        assert [g[1] for g in got] == [m.name for m in want]
        for g, m in zip(got, want):
            assert file[int(g[2]) : int(g[3])] == t.extractfile(m).read()
    assert [g[4:] for g in got][:3] == [["000", "jpg"], ["000", "cls"], ["v1.2/001", "jpg"]]
    assert got[3][5] == "seg.png" and got[4][5] == ""
    for _ in range(3000):  # damaged archives are read or refused, but never crash
        bad = bytearray(file)
        for _ in range(rng.integers(1, 4)):
            at = int(rng.integers(0, len(bad) // 512)) * 512 + int(rng.integers(0, 512))
            bad[at] = int(rng.integers(0, 256))
            if rng.random() < 0.7:  # repair the checksum, so the damage gets past it
                h = at // 512 * 512
                bad[h + 148 : h + 156] = b" " * 8
                bad[h + 148 : h + 156] = b"%06o\0 " % sum(bad[h : h + 512])
        assert raw(cv, TAR, bytes(bad[: int(rng.integers(1, len(bad) + 1))]))[0] >= -1


def scene(seed, w, h, boxes=6):
    rng = np.random.default_rng(seed)
    corner = np.sort(rng.uniform(0, 1, (boxes, 2, 2)), 1) * [w, h]
    return rng.integers(0, 256, (h, w, 3), np.uint8), rng.integers(0, 9, (h, w), np.uint8), corner.reshape(-1, 4).astype(np.float32)


def take(out, mask, boxes, size):
    w, h, n = map(int, size)
    return out[: w * h * 3].reshape(h, w, 3), mask[: w * h].reshape(h, w), boxes[: n * 6].reshape(n, 6)


def room():
    return np.empty(1 << 20, np.uint8), np.empty(1 << 20, np.uint8), np.empty(600, np.float32), np.empty(3, np.uint64)


def change(cv, kind, im, mask, boxes, *how):
    outs, how, h, w = room(), np.array(how or [0], np.float32), *mask.shape
    args = [x for o in outs for x in (o, o.size)]
    assert cv.probe_change(kind, im.ravel(), im.size, mask.ravel(), mask.size, w, h, boxes.ravel(), boxes.size, how, how.size, *args) == 1
    return take(*outs)


SIZES = [(1, 1), (1, 9), (9, 1), (31, 17), (64, 48)]


@pytest.mark.parametrize("w,h", SIZES)
def test_flips_move_everything(cv, w, h):
    im, mask, boxes = scene(1, w, h)
    parts = tv_tensors.Image(im.transpose(2, 0, 1).copy()), tv_tensors.Mask(mask), tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(h, w))
    for kind, how in ((FLIP, v2.functional.horizontal_flip), (FLIP_DOWN, v2.functional.vertical_flip)):
        got = change(cv, kind, im, mask, boxes)
        want = [how(p).numpy() for p in parts]
        assert np.array_equal(got[0], want[0].transpose(1, 2, 0)) and np.array_equal(got[1], want[1])
        assert np.abs(got[2][:, 2:] - want[2]).max() < 1e-5 and np.array_equal(got[2][:, 0], np.arange(6))


@pytest.mark.parametrize("w,h", SIZES)
def test_crop_moves_everything(cv, w, h):
    im, mask, boxes = scene(2, w, h)
    for x, y, nw, nh in [(0, 0, w, h), (w // 3, h // 4, max(w // 2, 1), max(h // 2, 1)), (-3, -5, w + 7, h + 6), (w // 2, -2, w, 3), (w + 5, 0, 4, 4)]:
        got = change(cv, CROP, im, mask, boxes, x, y, nw, nh, 0, 0.3)
        want = F.crop(torch.tensor(im.transpose(2, 0, 1)), y, x, nh, nw).numpy().transpose(1, 2, 0)
        assert np.array_equal(got[0], want)
        inside = F.crop(torch.ones(1, h, w), y, x, nh, nw)[0].numpy() > 0
        assert np.array_equal(got[1], np.where(inside, F.crop(torch.tensor(mask)[None], y, x, nh, nw)[0].numpy(), 255))
        moved = tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(h, w))
        moved = v2.functional.crop(moved, y, x, nh, nw)
        moved = v2.functional.clamp_bounding_boxes(moved).numpy()
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
        keep = (area(moved) > 0) & (area(moved) >= 0.3 * area(boxes))
        assert np.array_equal(got[2][:, 0], np.flatnonzero(keep))
        assert np.abs(got[2][:, 2:] - moved[keep]).max(initial=0) < 1e-5


@pytest.mark.parametrize("w,h", SIZES)
def test_resize_moves_everything(cv, w, h):
    im, mask, boxes = scene(3, w, h)
    for nw, nh in [(1, 1), (40, 30), (13, 70), (37, 29), (w * 2, h * 3)]:
        got = change(cv, RESIZE, im, mask, boxes, nw, nh)
        assert np.array_equal(got[0], np.asarray(Image.fromarray(im).resize((nw, nh), Image.BILINEAR)))
        assert np.array_equal(got[1], np.asarray(Image.fromarray(mask).resize((nw, nh), Image.NEAREST)))
        want = v2.functional.resize(tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(h, w)), [nh, nw]).numpy()
        assert np.abs(got[2][:, 2:] - want).max() < 1e-4 * max(nw / w, 1)


@pytest.mark.parametrize("w,h", SIZES)
def test_colour_equals_torchvision(cv, w, h):
    im, mask, boxes = scene(4, w, h)
    for picture in (im, im // 255 * 255, np.full_like(im, 200)):
        for b, c, s in [(1, 1, 1), (0, 1, 1), (1.3, 1, 1), (1, 0.4, 1), (1, 1.7, 1), (1, 1, 0), (1, 1, 2.2), (0.8, 1.25, 0.6), (1.4, 0.7, 1.4)]:
            want = Image.fromarray(picture)
            for f, k in ((F.adjust_brightness, b), (F.adjust_contrast, c), (F.adjust_saturation, s)):
                want = f(want, k)
            assert np.array_equal(change(cv, COLOUR, picture, mask, boxes, b, c, s)[0], np.asarray(want)), (b, c, s)


def join(cv, scenes, share, ow, oh, x, y, least=0.0):
    im, mask, boxes = (np.concatenate([s[i].ravel() for s in scenes]) for i in range(3))
    outs, (h, w) = room(), scenes[0][1].shape
    args = [a for o in outs for a in (o, o.size)]
    assert cv.probe_join(im, im.size, mask, mask.size, w, h, boxes, boxes.size, share, ow, oh, x, y, least, *args) == 1
    return take(*outs)


@pytest.mark.parametrize("share", [0.0, 0.3, 0.5, 0.77, 1.0])
def test_mixup(cv, share):
    a, b = scene(5, 31, 17, 2), scene(6, 31, 17, 2)
    im, mask, boxes = join(cv, [a, b], share, 0, 0, 0, 0)
    exact = share * a[0].astype(np.float64) + (1 - share) * b[0]
    assert np.abs(im - exact).max() <= 0.5 + 1e-4
    assert np.array_equal(mask, a[1] if share >= 0.5 else b[1])
    assert np.array_equal(boxes[:, 2:], np.concatenate([a[2], b[2]]))
    assert np.allclose(boxes[:, 1], [share, share, 1 - share, 1 - share], atol=1e-6)


@pytest.mark.parametrize("x,y", [(40, 30), (0, 0), (80, 60), (70, 5), (31, 17)])
def test_mosaic(cv, x, y):
    four = [scene(i, 31, 17, 2) for i in range(4)]
    im, mask, boxes = join(cv, four, -1, 80, 60, x, y, 0.2)
    big, big_mask, want = np.full((160, 180, 3), 114, np.uint8), np.full((160, 180), 255, np.uint8), []  # room to stick out
    for i, (p, m, b) in enumerate(four):
        left, top = x - 31 if i % 2 == 0 else x, y - 17 if i < 2 else y
        big[top + 50 : top + 67, left + 50 : left + 81] = p
        big_mask[top + 50 : top + 67, left + 50 : left + 81] = m
        for k, q in enumerate(b + np.float32([left, top, left, top])):
            cut = np.clip(q, 0, [80, 60, 80, 60]).astype(np.float32)
            area, whole = (cut[2] - cut[0]) * (cut[3] - cut[1]), (q[2] - q[0]) * (q[3] - q[1])
            if area > 0 and area >= 0.2 * whole:
                want.append([2 * i + k, 1, *cut])
    assert np.array_equal(im, big[50:110, 50:130]) and np.array_equal(mask, big_mask[50:110, 50:130])
    assert np.allclose(boxes, np.array(want, np.float32).reshape(-1, 6), atol=1e-5)


def test_background_loading_gives_the_same_pictures(cv):
    files = []
    for seed, (w, h) in enumerate([(320, 240), (200, 300)]):
        f = io.BytesIO()
        Image.fromarray(scene(seed, w, h)[0]).save(f, "png")
        files.append(np.frombuffer(f.getvalue(), np.uint8).copy())
    out = np.empty(6)
    assert cv.probe_prefetch(files[0], files[0].size, files[1], files[1].size, 40, 1, out, out.size) == 1
    assert out[2] == out[5] > 0
    assert out[4] < out[1] + 4  # waiting between threads costs a few allocations at most
