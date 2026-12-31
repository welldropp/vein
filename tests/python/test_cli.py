# SPDX-License-Identifier: MIT
"""The `vein` program, against the Python package."""
import json

import numpy as np
import pytest
import vein
from tiny import KINDS, png, scene

COLOURS = {"blue": (40, 60, 220), "green": (40, 190, 60), "red": (220, 40, 40)}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("folder"), np.random.default_rng(0)
    for name, colour in COLOURS.items():
        (root / name).mkdir()
        for i in range(4):
            rgb = rng.integers(80, 140, (40, 48, 3), np.uint8)
            rgb[8:30, 10:36] = colour
            (root / name / f"{i}.png").write_bytes(png(rgb))
    return root


@pytest.fixture(scope="module")
def coco(tmp_path_factory):
    root = tmp_path_factory.mktemp("coco")
    images, notes = [], []
    for i in range(6):
        rgb, rows = scene(i)
        (root / f"{i}.png").write_bytes(png(rgb))
        images.append({"id": i, "file_name": f"{i}.png", "width": 160, "height": 120})
        for x0, y0, x1, y1, c in rows.tolist():
            w, h = x1 - x0, y1 - y0
            notes.append({"id": len(notes) + 1, "image_id": i, "category_id": int(c) + 5, "bbox": [x0, y0, w, h], "area": w * h, "iscrowd": 0})
    kinds = [{"id": c + 5, "name": n} for c, n in enumerate(KINDS)]
    (root / "labels.json").write_text(json.dumps({"images": images, "annotations": notes, "categories": kinds}))
    return root


def numbers(text):
    return {line.split()[0]: line.split()[1] for line in text.splitlines() if len(line.split()) > 1}


def test_train_eval_and_go_on(cli, folder, tmp_path, lib):
    out, run = tmp_path / "m.safetensors", tmp_path / "m.run"
    # Four passes, then a fifth from the saved run.
    plan = ("--size", 32, "--batch", 6, "--rate", 0.002, "--vary", "flip,colour", "--seed", 3)
    said = cli("train", folder, out, *plan, "--epochs", 4, "--run", run)
    assert "12 pictures, 3 classes, 8 steps" in said and said.count("pass ") == 4
    assert "going on after step 8" in cli("train", folder, tmp_path / "n.vein", *plan, "--epochs", 5, "--run", run)
    assert cli("train", folder, tmp_path / "again.safetensors", *plan, "--epochs", 4).count("pass ") == 4
    assert (tmp_path / "again.safetensors").read_bytes() == out.read_bytes()

    top = numbers(cli("eval", out, folder))
    photos = vein.ImageFolder(folder)
    with lib.load(out) as m:
        assert m.labels == sorted(COLOURS) == photos.classes
        right = np.mean([m.predict(p)[0].class_id == c for p, c in photos])
    assert float(top["top-1"]) == pytest.approx(right, abs=1e-4) and top["top-5"] == "1.0000"


def test_finetune(cli, folder, tmp_path, lib):
    start = tmp_path / "start.safetensors"
    start.write_bytes(vein.reference("resnet18", 10, (32, 32), lib=lib))
    said = cli("finetune", start, folder, tmp_path / "f.onnx", "--epochs", 1, "--batch", 6, "--lora", 2)
    assert "wrote" in said
    info = numbers(cli("info", tmp_path / "f.onnx"))
    assert info["classes"] == "3:" and info["postprocess"] == "classify"


def test_detector(cli, coco, detector, tmp_path):
    model = tmp_path / "d.safetensors"
    model.write_bytes(detector)
    before = numbers(cli("eval", model, coco / "labels.json", "--images", coco))
    assert float(before["AP50"]) > 0.5
    said = cli("finetune", model, coco / "labels.json", tmp_path / "e.safetensors", "--images", coco, "--epochs", 1, "--batch", 6, "--rate", 1e-5)
    assert "6 pictures, 2 classes, 1 steps" in said
    after = numbers(cli("eval", tmp_path / "e.safetensors", coco / "labels.json", "--images", coco))
    assert float(after["AP50"]) > 0.5
    text = cli("predict", model, coco / "3.png", "--limit", 1)
    assert "1 answer\n" in text and " at " in text


def test_export_and_bench(cli, detector, tmp_path):
    model = tmp_path / "d.safetensors"
    model.write_bytes(detector)
    want = cli("info", model).split("file ")[0]
    for name in ("d.onnx", "d.gguf", "d.vein"):
        cli("export", model, tmp_path / name)
        assert cli("info", tmp_path / name).split("file ")[0] == want
    cli("export", model, tmp_path / "half.safetensors", "--kind", "f16")
    assert (tmp_path / "half.safetensors").stat().st_size < 0.7 * model.stat().st_size
    said = numbers(cli("bench", model, "--seconds", 1))
    assert int(said["runs"]) >= 5 and float(said["fastest"]) <= float(said["median"])


def test_info_counts_like_pytorch(cli, tmp_path, lib):
    models = pytest.importorskip("torchvision").models
    (tmp_path / "m").write_bytes(vein.reference("mobilenet_v2", 1000, lib=lib))
    assert int(numbers(cli("info", tmp_path / "m"))["parameters"]) == sum(p.numel() for p in models.mobilenet_v2().parameters())


def test_links_work_like_what_they_point_to(cli, folder, coco, detector, tmp_path):
    (tmp_path / "link").symlink_to(folder, target_is_directory=True)
    model, linked = tmp_path / "m", tmp_path / "m2"
    cli("train", tmp_path / "link", model, "--size", 32, "--epochs", 1, "--batch", 4)
    linked.symlink_to(model)
    assert cli("eval", linked, tmp_path / "link") == cli("eval", model, folder)
    (tmp_path / "d").write_bytes(detector)
    (tmp_path / "l.json").symlink_to(coco / "labels.json")
    assert cli("eval", tmp_path / "d", tmp_path / "l.json", "--images", coco) == cli("eval", tmp_path / "d", coco / "labels.json", "--images", coco)


def test_mistakes_get_a_reason(cli, coco, detector, folder, tmp_path):
    model, bad = tmp_path / "d.safetensors", tmp_path / "bad"
    model.write_bytes(detector)
    bad.write_bytes(b"no picture, no model")
    (tmp_path / "empty").mkdir()
    out = tmp_path / "x"
    for args, words in [
        (("info", bad), "damaged"), (("info", tmp_path / "none"), "none"), (("predict", model, bad), "can't read"),
        (("predict", model), "at least one picture"), (("eval", model, folder), "needs a COCO file"),
        (("eval", model, coco / "labels.json"), "--images"), (("eval", model, tmp_path / "empty"), "no pictures"),
        (("train", folder, out, "--net", "nonet"), "nonet"), (("train", folder, out, "--rate", "0"), "--rate"),
        (("train", folder, out, "--vary", "spin"), "spin"), (("train", folder, out, "--batch", "0"), "--batch"),
        (("train", folder, out, "--batch", "1", "--size", "32"), "at least 2"), (("export", model, out, "-k", "zip"), "zip"),
        (("finetune", model, folder, out), "can't fit"), (("bench", model, "--seconds", 0), "--seconds"),
    ]:
        assert words in cli(*args, status=1), args
        assert not out.exists()
    outside = json.loads((coco / "labels.json").read_text())
    outside["images"][0]["file_name"] = "../secret.png"
    (tmp_path / "o.json").write_text(json.dumps(outside))
    assert "outside" in cli("eval", model, tmp_path / "o.json", "--images", coco, status=1)
    assert "unrecognized" in cli("fly", status=2)
