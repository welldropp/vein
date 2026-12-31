"""Resizing against Pillow and whole pipelines, from an image file to the input tensor, against torchvision."""
import ctypes as ct
import io

import numpy as np
import pytest
import torch
from PIL import Image
from test_cv import F64, SIZES, U8, pictures, probe, run  # noqa: F401
from torch import nn
from torchvision import transforms as T
from vein import VeinError, export_model

RESIZE = 10
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@pytest.mark.parametrize("w,h", SIZES)
def test_resize_equals_pillow(probe, w, h):  # noqa: F811
    for c in (1, 3):
        for im in pictures(w, h, c):
            for to_w, to_h in [(w, h), (1, 1), (5, 3), (w * 2 + 1, h * 3), (max(1, w // 3), h), (w, max(1, h // 2)), (33, 47)]:
                for i, how in enumerate([Image.BILINEAR, Image.BICUBIC]):
                    want = np.asarray(Image.fromarray(im).resize((to_w, to_h), how))
                    got = run(probe, RESIZE, im, to_w, to_h, i, shape=want.shape)
                    assert np.array_equal(got, want), (c, to_w, to_h, how)


def load(lib, folder, shape, steps):
    path = folder / "p.safetensors"
    export_model(nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(shape)), 1)), shape, path, preprocess=steps)
    return lib.load(path)


def file_of(im, kind="PNG"):
    f = io.BytesIO()
    Image.fromarray(im).save(f, kind)
    return f.getvalue()


CASES = [
    ("resize 256;crop 224 224;mean 0.485 0.456 0.406;std 0.229 0.224 0.225", (3, 224, 224),
     T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])),
    ("resize 40 bicubic;crop 32 48", (3, 32, 48),
     T.Compose([T.Resize(40, T.InterpolationMode.BICUBIC), T.CenterCrop((32, 48)), T.ToTensor()])),
    ("resize 31 57", (3, 31, 57), T.Compose([T.Resize((31, 57)), T.ToTensor()])),
    ("crop 51 40;mean 0.5;std 0.5", (3, 51, 40), T.Compose([T.CenterCrop((51, 40)), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])),
    ("resize 28 28;mean 0.1307;std 0.3081", (1, 28, 28),
     T.Compose([T.Grayscale(), T.Resize((28, 28)), T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])),
]


@pytest.mark.parametrize("steps,shape,reference", CASES)
@pytest.mark.parametrize("w,h", [(1, 1), (300, 200), (57, 31), (45, 260), (640, 480)])
def test_file_to_tensor_equals_torchvision(lib, tmp_path, steps, shape, reference, w, h):
    im = next(pictures(w, h, 3))
    with load(lib, tmp_path, shape, steps) as net:
        want = reference(Image.fromarray(im)).permute(1, 2, 0).numpy()[None]
        assert np.array_equal(net.prepare(file_of(im)), want)


def test_jpeg_file_to_tensor_equals_torchvision(lib, tmp_path):
    steps, shape, reference = CASES[0]
    im = np.asarray(Image.fromarray(next(pictures(40, 30, 3))).resize((500, 375), Image.BICUBIC))
    with load(lib, tmp_path, shape, steps) as net:
        for quality in (30, 75, 95):
            for subsampling in (0, 1, 2):
                f = io.BytesIO()
                Image.fromarray(im).save(f, "JPEG", quality=quality, subsampling=subsampling)
                want = reference(Image.open(f).convert("RGB")).permute(1, 2, 0).numpy()[None]
                assert np.array_equal(net.prepare(f.getvalue()), want), (quality, subsampling)


def test_allocations_per_frame(probe):  # noqa: F811
    """Preparing a frame allocates nothing. Decoding one allocates; docs/STATUS.md has the numbers."""
    probe.probe_frame_allocs.argtypes = [U8, ct.c_size_t, U8, ct.c_size_t, ct.c_uint32, F64, ct.c_size_t]
    for kind in ("PNG", "JPEG"):
        a, b = (np.frombuffer(file_of(next(pictures(w, h, 3)), kind), np.uint8) for w, h in [(320, 240), (200, 260)])
        out = np.zeros(2)
        assert probe.probe_frame_allocs(a, a.size, b, b.size, 5, out, 2) == 1
        print(f"\nheap allocations per {kind} frame: decode {out[0]:.1f}, decode and prepare {out[1]:.1f}")
        assert out[0] == out[1]


def test_colour_order_letterbox_and_alpha(lib, tmp_path):
    im = next(pictures(100, 41, 3))
    with load(lib, tmp_path, (3, 64, 64), "letterbox 64 64 114;bgr") as net:
        want = np.full((64, 64, 3), 114, np.uint8)
        want[19:45] = np.asarray(Image.fromarray(im).resize((64, 26), Image.BILINEAR))
        got = net.prepare(file_of(im))
        assert np.array_equal(got[0], torch.from_numpy(want[..., ::-1].copy()).float().div(255).numpy())
        see_through = np.dstack([im, next(pictures(100, 41, 1))])
        assert np.array_equal(net.prepare(file_of(see_through)), got)


def test_prepared_pictures_run(lib, tmp_path):
    im = next(pictures(80, 60, 3))
    with load(lib, tmp_path, (3, 16, 16), "resize 16 16") as net:
        assert net.run(net.prepare(file_of(im))).shape == (1, 1)
    with lib.load(tmp_path / "p.safetensors", engine="heme") as net:
        assert net.run(net.prepare(file_of(im))).shape == (1, 1)


@pytest.mark.parametrize("steps", [
    "resize", "resize 0", "resize 1 2 3", "resize -5", "resize 99999999999999999999", "crop 4", "letterbox 4 4 256", "letterbox 4 4",
    "std 0", "std nan", "mean inf", "mean 1 2", "bgr;bgr", "spin 4", ";", "resize 16 16;", "crop 8 8", ";".join(["crop 16 16"] * 17), "resize 16 bicubic bicubic",
])
def test_bad_steps_are_refused(lib, tmp_path, steps):
    with load(lib, tmp_path, (3, 16, 16), steps) as net, pytest.raises(VeinError) as e:
        net.prepare(file_of(np.zeros((9, 9, 3), np.uint8)))
    assert e.value.status == -4


def test_missing_steps_bad_files_and_huge_results(lib, tmp_path):
    with load(lib, tmp_path, (3, 16, 16), None) as net, pytest.raises(VeinError) as e:
        net.prepare(file_of(np.zeros((9, 9, 3), np.uint8)))
    assert e.value.status == -4
    with load(lib, tmp_path, (3, 16, 16), "resize 30000;crop 16 16") as net:
        with pytest.raises(VeinError) as e:
            net.prepare(b"not an image")
        assert e.value.status == -9 or e.value.status == -8
        with pytest.raises(VeinError) as e:  # the longer side would be 270,000
            net.prepare(file_of(np.zeros((1, 9, 3), np.uint8)))
        assert e.value.status == -10
