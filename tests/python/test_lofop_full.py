# SPDX-License-Identifier: MIT
"""Interoperability tests with representative models and dataset interfaces."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import vein
from vein.adapters import decode_queries


class Wrapped:
    def __init__(self, module):
        self.module = module

    def export_module(self):
        return self.module


def test_classifier_adapter(tmp_path):
    torch.manual_seed(17)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
    x = torch.randn(2, 3, 32, 32)
    path = tmp_path / "exported.safetensors"
    with vein.Adapter.from_lofop(Wrapped(model), (3, 32, 32), path=path) as net:
        got = net.run(x.permute(0, 2, 3, 1).contiguous())
        np.testing.assert_allclose(got, model(x).detach().numpy(), rtol=0, atol=1e-5)
        assert net.device == "edge"
    assert path.is_file()


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask = nn.Conv2d(3, 2, 1)
        self.points = nn.Conv2d(3, 6, 1)

    def forward(self, x):
        return self.mask(x), self.points(x)


def test_dense_multioutput_adapter():
    torch.manual_seed(18)
    model = Dense().eval()
    x = torch.randn(2, 3, 32, 32)
    with vein.Adapter.from_lofop(model, (3, 32, 32)) as net:
        for actual, expected in zip(net.run_all(x.permute(0, 2, 3, 1).contiguous()), model(x)):
            np.testing.assert_allclose(actual, expected.permute(0, 2, 3, 1).detach().numpy(), rtol=0, atol=1e-5)


def test_dataset_preserves_order_and_metadata(tmp_path):
    a = SimpleNamespace(bbox=(1, 2, 6, 8), category_id=9, is_crowd=False, keypoints=[(2, 3, 2)])
    b = SimpleNamespace(bbox=(0, 0, 7, 9), category_id=1, is_crowd=True)
    sample = SimpleNamespace(annotations=[a, b], image="frame.png")
    dataset = SimpleNamespace(categories=[SimpleNamespace(id=9, name="person"), SimpleNamespace(id=1, name="other")],
                              image_root=tmp_path, samples=[sample], image_path=lambda s: tmp_path / s.image)
    result = vein.Dataset.from_lofop(dataset)
    assert result.classes == ["person", "other"]
    np.testing.assert_array_equal(result[0][1], [[1, 2, 6, 8, 0]])
    assert result.annotations.samples[0].annotations[0].keypoints == [(2, 3, 2)]
    assert vein.Dataset.from_lofop(dataset, task="classify")[0][1] == 0


@pytest.mark.parametrize("activation", ["sigmoid", "softmax"])
def test_query_top_k(activation):
    logits = torch.tensor([[3., 1., -2.], [4., 0., -3.], [0., 2., 5.]])
    boxes = torch.tensor([[.5, .5, .4, .4]] * 3)
    got = decode_queries(logits, boxes, size=(100, 200), top_k=2, activation=activation,
                         background=2 if activation == "softmax" else None)
    if activation == "sigmoid":
        want, idx = logits.sigmoid().flatten().topk(2)
        classes = idx % 3
    else:
        want, _ = logits.softmax(1)[:, :2].max(1).values.topk(2)
        classes = torch.zeros(2, dtype=torch.long)
    np.testing.assert_allclose(got[:, 4], want.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(got[:, 5], classes.numpy())
    np.testing.assert_allclose(got[:, :4], [[60, 30, 140, 70]] * 2, rtol=0, atol=1e-5)


def test_explicit_gpu_is_not_silently_routed_to_cpu():
    with pytest.raises(RuntimeError, match="GPU"):
        vein.load(b"", device="gpu")


@pytest.mark.parametrize("format", ["coco", "yolo", "voc"])
def test_real_lofop_dataset(tmp_path, format):
    """Use LOFOP's installed public dataset API when available."""
    import json
    from PIL import Image

    pytest.importorskip("lofop")
    from lofop.data.manager import load_dataset, save_dataset
    Image.new("RGB", (32, 32)).save(tmp_path / "frame.png")
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "frame.png", "width": 32, "height": 32}],
        "categories": [{"id": 7, "name": "person"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [1, 2, 5, 6], "area": 30, "iscrowd": 0}],
    }))
    source = load_dataset("coco", path, image_root=tmp_path)
    if format == "coco":
        from_path = vein.Dataset.from_lofop(path, format="coco", image_root=tmp_path)
    else:
        target = tmp_path / format
        save_dataset(source, format, target)
        from_path = vein.Dataset.from_lofop(target, format=format)
    dataset = vein.Dataset.from_lofop(source)
    np.testing.assert_array_equal(dataset[0][1], [[1, 2, 6, 8, 0]])
    np.testing.assert_array_equal(from_path[0][1], dataset[0][1])
    images, targets = next(iter(vein.DataLoader(dataset, (32, 32), "resize 32 32", batch_size=1, workers=1)))
    assert images.shape == (1, 32, 32, 3)
    np.testing.assert_array_equal(targets[0], dataset[0][1])


def test_torchvision_fcos_adapter():
    from torchvision.models.detection import fcos_resnet50_fpn
    torch.manual_seed(4)
    model = fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=3).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        parts = model.head(list(model.backbone(x).values()))
        want = torch.cat([parts[key] for key in ("cls_logits", "bbox_regression", "bbox_ctrness")], 2).numpy()
    with vein.Adapter.from_lofop(model, (3, 128, 128)) as net:
        got = net.run(x.permute(0, 2, 3, 1).contiguous()).reshape(want.shape)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)


def test_import_model_file(tmp_path):
    source = tmp_path / "source.safetensors"
    source.write_bytes(vein.reference("mobilenet_v3_small", 2, (64, 64)))
    with vein.Adapter.from_lofop(source, (3, 64, 64), path=tmp_path / "converted.safetensors") as model:
        assert model.run(np.zeros((1, 64, 64, 3), np.float32)).shape == (1, 2)
    assert (tmp_path / "converted.safetensors").is_file()


@pytest.mark.parametrize("name", ["lofop-n", "lofop-seg", "lofop-pos", "lf-detr-n"])
def test_lofop_pipeline(name):
    lofop = pytest.importorskip("lofop")
    torch.manual_seed(17)
    options = {"num_keypoints": 3} if name == "lofop-pos" else {}
    detector = lofop.Detector(name, num_classes=2, image_size=64, device="cpu", **options)
    detector.model.score_threshold = 0
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        expected = detector.model.predict(x)[0]
    with vein.Adapter.from_lofop(detector, (3, 64, 64), backend="vein") as pipeline:
        actual = pipeline.predict(x)[0]
        assert pipeline.calls > 0
        count = len(pipeline.models)
        repeat = pipeline.predict(x.numpy())[0]
        assert len(pipeline.models) == count
        assert actual.keys() == expected.keys()
        assert expected["scores"].numel() > 0
        for key in expected:
            if torch.is_tensor(expected[key]):
                torch.testing.assert_close(actual[key], repeat[key], rtol=0, atol=0)
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=1e-5)
    assert not pipeline.models


@pytest.mark.parametrize("kind", ["csv", "jsonl", "webdataset"])
@pytest.mark.parametrize("task", ["classify", "detect"])
def test_manifest_batch(tmp_path, kind, task):
    import csv
    import json
    import tarfile
    from PIL import Image

    photo = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(photo)
    row = {"image": photo.name, "objects": [[2, 3, 14, 15, 1]], "label": 1}
    source = tmp_path / kind
    if kind == "csv":
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
    elif kind == "jsonl":
        source.write_text(json.dumps(row) + "\n")
    else:
        meta = tmp_path / "photo.json"
        meta.write_text(json.dumps(row))
        with tarfile.open(source, "w") as tar:
            for path in [meta, photo]:
                tar.add(path, arcname=path.name)
    data = vein.Dataset.from_lofop(source, format=kind, task=task, classes=["a", "b"])
    x, y = next(iter(vein.DataLoader(data, (32, 32), "resize 32 32", workers=2)))
    assert x.shape == (1, 32, 32, 3)
    np.testing.assert_array_equal(y[0], row["label"] if task == "classify" else row["objects"])


def test_manifest_outside_root(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text("image,label\n../wrong.png,0\n")
    with pytest.raises(ValueError, match="outside"):
        vein.Dataset.from_lofop(path, format="csv", task="classify")


def test_batch_transforms():
    from vein.adapters import mixup, mosaic
    x = np.broadcast_to(np.arange(4, dtype=np.float32)[:, None, None, None], (4, 4, 4, 3))
    targets = [np.array([[0, 0, 4, 4, i]], np.float32) for i in range(4)]
    image, labels, weights = mixup(x[:2], targets[:2], share=0.75)
    assert np.all(image == 0.25)
    np.testing.assert_array_equal(weights, [0.75, 0.25])
    np.testing.assert_array_equal(labels[:, 4], [0, 1])
    image, rows = mosaic(x, targets)
    np.testing.assert_array_equal(image[::2, ::2, 0], [[0, 1], [2, 3]])
    np.testing.assert_array_equal(rows, [[0, 0, 2, 2, 0], [2, 0, 4, 2, 1],
                                         [0, 2, 2, 4, 2], [2, 2, 4, 4, 3]])
    assert mosaic(x, targets, least=0.3)[1].shape == (0, 5)
