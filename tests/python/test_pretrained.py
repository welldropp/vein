# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pretrained networks on real photos. Skipped unless tools/fetch_pretrained.py has been run."""
import numpy as np
import pytest
import torch
import torchvision.models as tv
from conftest import ROOT
from PIL import Image
from safetensors.torch import load_file
from test_export import engine  # noqa: F401  (a fixture)
from torchvision import transforms as T
from vein import export_model

DATA = ROOT / "data"
PHOTOS = sorted((DATA / "photos").glob("*.jpg"))
pytestmark = pytest.mark.skipif(len(PHOTOS) < 100, reason="run tools/fetch_pretrained.py first")
PREPARE = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def renamed(saved):
    """timm's names for MobileNetV2's layers, turned into torchvision's."""
    pairs = {"conv_stem": "features.0.0", "bn1": "features.0.1", "conv_head": "features.18.0", "bn2": "features.18.1", "classifier": "classifier.1"}
    blocks = sorted({tuple(map(int, k.split(".")[1:3])) for k in saved if k.startswith("blocks.")})
    for i, (stage, at) in enumerate(blocks):
        parts = ["conv_dw", "bn1", "conv_pw", "bn2"] if i == 0 else ["conv_pw", "bn1", "conv_dw", "bn2", "conv_pwl", "bn3"]
        places = ["0.0", "0.1", "1", "2"] if i == 0 else ["0.0", "0.1", "1.0", "1.1", "2", "3"]
        pairs |= {f"blocks.{stage}.{at}.{p}": f"features.{i + 1}.conv.{q}" for p, q in zip(parts, places)}
    return {f"{pairs[k.rpartition('.')[0]]}.{k.rpartition('.')[2]}": v for k, v in saved.items()}


def pretrained(name):
    model = getattr(tv, name)()
    saved = load_file(DATA / "pretrained" / f"{name}.safetensors")
    model.load_state_dict(renamed(saved) if name == "mobilenet_v2" else saved)
    return model.eval()


@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v2"])
def test_same_answers_on_100_photos(engine, tmp_path, name):  # noqa: F811
    model = pretrained(name)
    export_model(model, (3, 224, 224), tmp_path / "m")
    x = torch.stack([PREPARE(Image.open(p).convert("RGB")) for p in PHOTOS[:100]])
    with torch.no_grad():
        want = torch.cat([model(part) for part in x.split(10)]).numpy()
    file, nhwc = np.fromfile(tmp_path / "m", np.uint8), x.permute(0, 2, 3, 1).contiguous().numpy()
    # Trained weights give confident and varied answers; badly mapped ones would not.
    assert np.median(torch.softmax(torch.tensor(want), 1).max(1).values) > 0.2
    assert len(set(want.argmax(1))) > 40
    for which in (0, 1):
        out = np.empty_like(want)
        for i in range(0, 100, 10):  # Heme needs several GB for 100 images at once
            part, to = nhwc[i : i + 10], out[i : i + 10]
            assert engine(file, file.size, part, part.size, 10, which, 1, to, to.size) > 0
        assert np.array_equal(out.argmax(1), want.argmax(1))
        worst = np.abs(out - want).max()
        print(f"{name}, engine {which}: largest difference {worst:.1e}, largest output {np.abs(want).max():.1f}")
        assert worst < 1e-4
