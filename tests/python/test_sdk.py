# SPDX-License-Identifier: MIT
"""The Python package beyond running a network: several outputs, answers, videos, data and training."""
import ctypes as ct
import io
import json

import numpy as np
import pytest
import torch
import vein
from PIL import Image
from safetensors import safe_open
from tiny import KINDS, SIDE, STEPS, png, scene
from torch import nn

@pytest.fixture(scope="module", autouse=True)
def default_library(lib):
    from vein import bridge

    before, bridge._default = bridge._default, lib
    yield
    bridge._default = before


class Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Conv2d(3, 6, 3, 2, 1), nn.Conv2d(6, 4, 1), nn.Conv2d(6, 5, 3, 2, 1)

    def forward(self, x):
        y = self.a(x).relu()
        return {"small": self.c(y), "deep": (y, self.b(y).sigmoid())}


def test_several_outputs(lib, tmp_path):
    torch.manual_seed(4)
    net, x = Branches().eval(), torch.randn(3, 3, 12, 10)
    vein.export_model(net, (3, 12, 10), tmp_path / "m")
    with torch.no_grad():
        want = net(x)
    want = [want["small"], *want["deep"]]
    vein.export(net, (3, 12, 10), tmp_path / "m.onnx")
    vein.convert(tmp_path / "m", tmp_path / "m.vein")
    for name in ("m", "m.onnx", "m.vein"):
        with vein.load(tmp_path / name, engine="heme") as m:  # Heme can't, so core does
            assert m.engine == "core" and m.output_shapes == [(3, 3, 5), (6, 5, 6), (6, 5, 4)]
            assert m.output_shape == (3, 3, 5)
            got = m.run_all(x.permute(0, 2, 3, 1))
            for a, b in zip(got, want):
                assert b.abs().max() > 0.1 and np.abs(a - b.permute(0, 2, 3, 1).numpy()).max() < 1e-5
            assert np.array_equal(m.run(x.permute(0, 2, 3, 1)), got[0].reshape(3, -1))
            with pytest.raises(vein.VeinError):
                lib._call("vein_model_output", m._handle, 3, got[0].ctypes.data_as(ct.POINTER(ct.c_float)), got[0].size)


def test_onnx_file_agrees_with_onnxruntime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(5)
    x = torch.randn(2, 3, 12, 10)
    vein.export(Branches().eval(), (3, 12, 10), tmp_path / "m.onnx")
    theirs = ort.InferenceSession(tmp_path / "m.onnx").run(None, {"input": x.numpy()})
    with vein.load(tmp_path / "m.onnx") as m:
        ours = m.run_all(x.permute(0, 2, 3, 1))
    assert len(ours) == len(theirs) == 3
    for a, b in zip(ours, theirs):
        assert np.abs(a - b.transpose(0, 2, 3, 1)).max() < 1e-5


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_arrays_are_not_copied(kind, tmp_path):
    vein.export_model(nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(32, 5)).eval(), (1, 6, 6), tmp_path / "m")
    x = np.random.default_rng(0).normal(size=(2, 6, 6, 1)).astype(np.float32)
    from vein.bridge import _array

    given = torch.from_numpy(x) if kind == "torch" else x
    assert np.shares_memory(_array(given, np.float32), x)
    with vein.load(tmp_path / "m") as m:
        out = np.empty((2, 5), np.float32)
        assert m.run(given, out=out) is out and np.array_equal(out, m.run(x))
        assert torch.from_dlpack(out).numpy().ctypes.data == out.ctypes.data
        for bad in (np.empty((2, 4), np.float32), np.empty((2, 5)), np.empty((4, 5), np.float32)[::2]):
            with pytest.raises(ValueError):
                m.run(x, out=bad)


def test_predict_finds_objects(detector):
    rgb, rows = scene(3)
    with vein.load(detector) as m:
        assert m.labels == KINDS and m.preprocess == STEPS and m.postprocess.startswith("fcos")
        found = m.predict(rgb, min_score=0.3)
        assert sorted(i.label for i in found) == ["bar", "box"]
        for item in found:
            assert np.abs(np.array(item.box) - rows[item.class_id, :4]).max() < 8
        assert list(found.scores) == sorted(found.scores, reverse=True)
        rgba = np.dstack([rgb, np.full(rgb.shape[:2], 7, np.uint8)])
        assert list(m.predict(rgba, 0.3)) == list(m.predict(png(rgb), 0.3)) == list(found)
        assert len(m.predict(rgb, 0.3, limit=1)) == 1 and m.predict(rgb, 0.3, limit=1)[0] == found[0]
        assert len(m.predict(rgb, min_score=1.0)) == 0
        for bad in (rgb[..., :2], rgb.astype(np.float32), rgb[0]):
            with pytest.raises(ValueError):
                m.predict(bad)


def test_video_follows_objects(detector):
    rgb, _ = scene(3)
    with vein.load(detector) as m, m.video(follow=True) as follow, m.video() as plain:
        seen = []
        for k in range(8):
            frame = np.roll(rgb, 2 * k, axis=1)
            assert list(plain.next(frame, 0.3)) == list(m.predict(frame, 0.3))
            seen.append({i.label: i.track for i in follow.next(frame, 0.3)})
        assert set(seen[-1]) == set(KINDS) and 0 not in seen[-1].values()
        assert seen[-1] == seen[-2] and len(set(seen[-1].values())) == 2
        first = plain.next(rgb, 0.3)
        kept = first.boxes.copy()
        plain.next(np.roll(rgb, 30, axis=1), 0.3)
        assert np.array_equal(kept, first.boxes)  # a result is not overwritten by the next frame
    with pytest.raises(vein.VeinError):
        follow.next(rgb)


def test_a_classifier_answers_with_labels(tmp_path):
    torch.manual_seed(6)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4)).eval()
    vein.export_model(net, (3, 32, 32), tmp_path / "m", preprocess="resize 32 32;mean 0.5;std 0.5", postprocess="classify",
                      labels=["a", "b", "c", "d"])
    rgb, _ = scene(1)
    for engine in ("core", "heme"):
        with vein.load(tmp_path / "m", engine) as m:
            assert m.engine == engine
            with torch.no_grad():
                p = net(torch.from_numpy(m.prepare(png(rgb))).permute(0, 3, 1, 2)).softmax(1).numpy()[0]
            got = m.predict(rgb, min_score=0.0)
            assert [i.class_id for i in got] == list(np.argsort(-p)) and got[0].label == "abcd"[p.argmax()]
            assert np.abs(got.scores - np.sort(p)[::-1]).max() < 1e-5
    with pytest.raises(vein.VeinError) as e:  # a file that doesn't say how to prepare pictures
        vein.export_model(net, (3, 32, 32), tmp_path / "n")
        vein.load(tmp_path / "n").predict(rgb)
    assert e.value.status == -4


@pytest.fixture
def folder(tmp_path):
    rng = np.random.default_rng(2)
    for c, colour in {"blue": (30, 60, 220), "green": (40, 200, 60), "red": (220, 50, 40)}.items():
        (tmp_path / "set" / c).mkdir(parents=True)
        for i in range(9):
            rgb = np.clip(np.array(colour) + rng.normal(0, 40, (int(rng.integers(30, 60)), 40, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(rgb).save(tmp_path / "set" / c / f"{i}.png")
    return tmp_path / "set"


def test_loader(folder):
    photos = vein.ImageFolder(folder)
    assert photos.classes == ["blue", "green", "red"] and len(photos) == 27
    make = lambda **kw: vein.DataLoader(photos, (32, 32), "resize 32 32;mean 0.5;std 0.5", batch_size=8, **kw)  # noqa: E731
    a, b = [list(make(seed=5, vary=("flip", "crop", "colour"), workers=w)) for w in (1, 4)]
    assert [len(x) for x, _ in a] == [8, 8, 8, 3] and len(make()) == 4 and len(make(drop_last=True)) == 3
    assert all(np.array_equal(p, r) and np.array_equal(q, s) for (p, q), (r, s) in zip(a, b))
    again = make(seed=5)
    one, two = [np.concatenate([y for _, y in again]) for _ in range(2)]
    assert sorted(one) == sorted(two) and not np.array_equal(one, two)
    plain = make(shuffle=False)
    x, y = next(iter(plain))
    assert list(y) == [0] * 8
    # the same pixels that a model prepares for itself
    want = np.asarray(Image.open(photos[0][0]).resize((32, 32), Image.BILINEAR), np.float32) / 127.5 - 1
    assert np.abs(x[0] - want).max() < 0.02
    (folder / "red" / "0.png").write_bytes(b"not a picture")
    with pytest.raises(vein.VeinError, match="0.png"):
        list(make())
    with pytest.raises(ValueError):
        make(vary=["spin"])


def test_coco_boxes_follow_the_picture(tmp_path):
    rgb, rows = scene(2)
    (tmp_path / "images").mkdir()
    Image.fromarray(rgb).save(tmp_path / "images/one.png")
    note = lambda r, i, crowd=0: {"image_id": 7, "category_id": [30, 10][int(r[4])], "iscrowd": crowd, "id": i,  # noqa: E731
                                  "bbox": [float(r[0]), float(r[1]), float(r[2] - r[0]), float(r[3] - r[1])]}
    data = {"images": [{"id": 7, "file_name": "one.png"}], "categories": [{"id": 30, "name": "box"}, {"id": 10, "name": "bar"}],
            "annotations": [note(rows[0], 1), note(rows[1], 2), note(rows[1], 3, crowd=1)]}
    (tmp_path / "a.json").write_text(json.dumps(data))
    found = vein.CocoObjects(tmp_path / "a.json", tmp_path / "images")
    assert found.classes == ["bar", "box"] and len(found[0][1]) == 2
    seen = 0
    for images, objects in (b for s in range(20) for b in vein.DataLoader(found, (SIDE, SIDE), f"letterbox {SIDE} {SIDE} 0", vary=("flip", "crop"), seed=s)):
        for x0, y0, x1, y1, c in objects[0]:
            part = images[0][int(np.ceil(y0)) + 1:int(y1) - 1, int(np.ceil(x0)) + 1:int(x1) - 1].mean((0, 1))
            assert part.argmax() == (2 if c == 0 else 0) and part.max() > 0.8  # blue bar, red box
            seen += 1
    assert seen > 25
    data["images"][0]["file_name"] = "../../secret.png"
    (tmp_path / "a.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outside"):
        vein.CocoObjects(tmp_path / "a.json", tmp_path / "images")


def test_fine_tuning(folder, tmp_path):
    photos = vein.ImageFolder(folder)
    steps = "resize 32 32;mean 0.5;std 0.5"
    loader = vein.DataLoader(photos, (32, 32), steps, batch_size=9, seed=1)
    start = vein.reference("resnet18", 10, (32, 32), seed=2)
    with vein.FineTuner(start, photos.classes) as t:
        t.note(preprocess=steps)
        assert t.input_shape == (32, 32, 3) and t.output_shape == (1, 1, 3)
        frozen = _tensors(t.to_bytes(), tmp_path)
        t.fit(loader, epochs=1, rate=1e-2)
        after = _tensors(t.to_bytes(), tmp_path)
        moved = {k for k in frozen if not np.array_equal(frozen[k], after[k])}
        assert moved and all(k.startswith("fc.") for k in moved if "running" not in k), moved
        assert t.unfreeze() > 50
        losses = t.fit(loader, epochs=7, rate=3e-3)
        assert losses[-1] < 0.3 * losses[0]
        t.save(tmp_path / "run.vein", "run")
        for ending in (".safetensors", ".onnx", ".gguf", ".vein"):
            t.save(tmp_path / f"m{ending}")
        same = [vein.load(tmp_path / f"m{e}") for e in (".safetensors", ".onnx", ".gguf", ".vein")] + [t.model()]
        x, y = next(iter(loader))
        want = same[0].run(x)
        assert (want.argmax(1) == y).mean() > 0.8 and vein.accuracy(same[0], loader) > 0.8
        for m in same:
            assert np.abs(m.run(x) - want).max() < 1e-5 and m.labels == photos.classes
        assert same[0].predict(photos[0][0])[0].label in photos.classes
        # going on from the saved run gives exactly the step the first trainer takes
        with vein.Trainer(tmp_path / "run.vein") as other:
            assert other.steps == t.steps == 24
            assert other.step(x, y, 1e-3) == t.step(x, y, 1e-3)
            assert other.to_bytes() == t.to_bytes()


def _tensors(data, folder):
    (folder / "t").write_bytes(data)
    with safe_open(folder / "t", "np") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def test_lora_and_wrong_use(tmp_path):
    start = vein.reference("resnet18", 5, (32, 32), seed=2)
    x, y = np.random.default_rng(0).normal(size=(2, 32, 32, 3)).astype(np.float32), [0, 1]
    with vein.FineTuner(start, 2, lora=2, rule="sgd", average=0.5) as t:
        before = _tensors(t.to_bytes(), tmp_path)
        t.step(x, y, 0.1)
        after = _tensors(t.to_bytes(), tmp_path)
        assert not np.array_equal(before["layer1.0.conv1.weight"], after["layer1.0.conv1.weight"])
        for images, labels in [(x, [0, 2]), (x[:, :31], y), (x, [np.zeros((0, 5))] * 2)]:
            with pytest.raises(vein.VeinError):
                t.step(images, labels, 0.1)
        with pytest.raises(ValueError):
            t.step(x, [0], 0.1)
        assert t.steps == 1
        with pytest.raises(vein.VeinError) as e:  # one image has no spread for the last batch norms
            with vein.Trainer(vein.reference("resnet18", 5, (32, 32))) as u:
                u.step(x[:1], [0], 0.1)
        assert e.value.status == -1
    with pytest.raises(vein.VeinError):
        t.step(x, y, 0.1)  # closed
    for bad in ({"average": 1.0}, {"decay": -1.0}, {"clip": float("nan")}):
        with pytest.raises(vein.VeinError):
            vein.Trainer(start, **bad)
    with pytest.raises(ValueError):
        vein.Trainer(start, rule="adam")
    with pytest.raises(vein.VeinError):
        vein.reference("resnet19", 5)
