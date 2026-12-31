# SPDX-License-Identifier: MIT
"""Times the whole way from a JPEG file to an answer, on 20 photos. Writes a Markdown table.

    python tools/fetch_pretrained.py                              # for the photos
    blood build vein.native --emit cdylib -o build/libvein.so
    blood build probe --emit cdylib -o build/libprobe.so
    python tools/bench_pipeline.py [threads] [network ...]

Three programs do the same job with the same weights: Vein alone; OpenCV for the picture and ONNX
Runtime for the network; PyTorch with torchvision. Each fits the photo inside the input
(letterbox), runs the network, and turns the output into classes or boxes. Vein and torchvision
average when they shrink a picture; OpenCV's bilinear resize only looks at four pixels, which is
quicker and less exact.

The detector has fresh weights and a low limit, so box selection gets 1,000 boxes from each of the
larger maps. That is the hardest case for it: a trained detector passes on far fewer.
"""
import ctypes
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

threads = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
if os.environ.get("BLOOD_THREADS") != str(threads):  # libvein reads what the process started with
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "BLOOD_THREADS": str(threads)})

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision.models as tv
from safetensors.torch import load_file
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.v2 import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sdk/python"), str(ROOT / "tests/python")]
import vein  # noqa: E402
from test_models import Detector  # noqa: E402

LOWEST, OVERLAP, MOST = 0.05, 0.6, 100
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
torch.set_num_threads(threads)
cv2.setNumThreads(threads)
photos = [p.read_bytes() for p in sorted((ROOT / "data/photos").glob("*.jpg"))[:20]]
if not photos:
    raise SystemExit("run python tools/fetch_pretrained.py first")


def fit(h, w, side):
    scale = min(side / h, side / w)
    nh, nw = round(h * scale), round(w * scale)
    return scale, nh, nw, (side - nh) // 2, (side - nw) // 2


class WithVein:
    name = "Vein"

    def __init__(self, file, onnx, model, side):
        self.net, self.file, self.side = vein.load(file), np.fromfile(file, np.uint8), side
        self.answer = ctypes.CDLL(str(ROOT / "build/libprobe.so")).probe_answer_ns
        self.answer.restype = ctypes.c_uint64

    def __call__(self, photo, lap):
        # `predict` is the one call an application makes. Its parts are timed apart from it, the
        # last one inside the library, so they don't add up to exactly the whole.
        self.net.predict(photo, limit=MOST)
        lap("whole")
        x = self.net.prepare(photo)
        lap("picture")
        y = self.net.run(x)
        lap("network")
        at = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        took = self.answer(at(self.file), ctypes.c_size_t(self.file.size), at(y), ctypes.c_size_t(y.size), self.side, 1)
        assert took
        lap("answer", took / 1e6)


class WithOpenCV:
    name = "OpenCV and ONNX Runtime"

    def __init__(self, file, onnx, model, side):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.run, self.side = ort.InferenceSession(onnx, options, providers=["CPUExecutionProvider"]), side
        self.input = self.run.get_inputs()[0].name
        spots = []
        for stride in (8, 16, 32, 64, 128):
            n = side // stride
            y, x = np.mgrid[:n, :n].reshape(2, -1) * stride
            spots.append(np.stack([x, y, np.full(n * n, stride)], 1))
        self.levels, self.spots = np.cumsum([len(s) for s in spots])[:-1], np.concatenate(spots).astype(np.float32)

    def __call__(self, photo, lap):
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        scale, nh, nw, top, left = fit(*rgb.shape[:2], self.side)
        page = np.full((self.side, self.side, 3), 114, np.uint8)
        page[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = ((page.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        lap("picture")
        y = self.run.run(None, {self.input: np.ascontiguousarray(x)})[0]
        lap("network")
        if y.ndim == 2 or y.shape[-1] == 1:
            e = np.exp(y.ravel() - y.max())
            answer = np.argsort(-e / e.sum())[:MOST]
        else:
            answer = self.boxes(y[0, :, 0].T, scale, top, left)
        lap("answer")
        return len(answer)

    def boxes(self, rows, scale, top, left):
        share = 1 / (1 + np.exp(-rows))
        scores = np.sqrt(share[:, :-5] * share[:, -1:])
        found, start = [], 0
        for s in np.split(scores, self.levels):
            cell, kind = np.nonzero(s > LOWEST)
            v = s[cell, kind]
            if len(v) > 1000:
                best = np.argpartition(-v, 1000)[:1000]
                cell, kind, v = cell[best], kind[best], v[best]
            found.append((cell + start, kind, v))
            start += len(s)
        cell, kind, v = (np.concatenate(p) for p in zip(*found))
        x, y, stride = self.spots[cell].T
        l, t, r, b = rows[cell, -5:-1].T * stride
        box = np.stack([x - l, y - t, l + r, t + b], 1)
        keep = cv2.dnn.NMSBoxesBatched(box, v, kind, LOWEST, OVERLAP)[:MOST]
        return (box[keep] - [left, top, 0, 0]) / scale


class WithTorch:
    name = "PyTorch and torchvision"

    def __init__(self, file, onnx, model, side):
        self.model, self.side = model, side
        self.mean, self.std = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]

    def __call__(self, photo, lap):
        rgb = decode_image(torch.frombuffer(bytearray(photo), dtype=torch.uint8), ImageReadMode.RGB)
        scale, nh, nw, top, left = fit(*rgb.shape[1:], self.side)
        page = torch.full((3, self.side, self.side), 114, dtype=torch.uint8)
        page[:, top:top + nh, left:left + nw] = TF.resize(rgb, [nh, nw], antialias=True)
        x = (page.float() / 255 - self.mean) / self.std
        lap("picture")
        if isinstance(self.model, Detector):
            m = self.model
            features = list(m.backbone(x[None]).values())
            parts = m.head(features)
            lap("network")
            images = torchvision_list(x)
            anchors = m.anchor_generator(images, features)
            sizes = [f.shape[2] * f.shape[3] for f in features]
            cut = {k: list(v.split(sizes, 1)) for k, v in parts.items()}
            answer = m.postprocess_detections(cut, [list(a.split(sizes)) for a in anchors], images.image_sizes)[0]["scores"]
        else:
            y = self.model(x[None])
            lap("network")
            answer = y.softmax(1).topk(MOST).values[0]
        lap("answer")
        return len(answer)


def torchvision_list(x):
    from torchvision.models.detection.image_list import ImageList

    return ImageList(x[None], [tuple(x.shape[1:])])


def bench(name, side, classes):
    with tempfile.TemporaryDirectory() as tmp:
        steps = f"letterbox {side} {side} 114;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"
        torch.manual_seed(0)
        if name.startswith("fcos"):
            Path(tmp, "m").write_bytes(vein.reference(name, classes, (side, side)))
            with vein.Trainer(f"{tmp}/m") as t:
                t.note(preprocess=steps, postprocess=f"fcos lowest={LOWEST} overlap={OVERLAP} most={MOST} offset=0")
                t.save(f"{tmp}/m", "f32")
            model = Detector(name[5:], classes, side, side).eval()
            model.load_state_dict(load_file(f"{tmp}/m"))
            model.score_thresh = LOWEST
        else:
            model = getattr(tv, name)(num_classes=classes).eval()
            vein.export(model, (3, side, side), f"{tmp}/m", preprocess=steps)
        vein.convert(f"{tmp}/m", f"{tmp}/m.onnx")
        ways = [w(f"{tmp}/m", f"{tmp}/m.onnx", model, side) for w in (WithVein, WithOpenCV, WithTorch)]
        times = [{} for _ in ways]
        with torch.inference_mode():
            for turn in range(2):  # the first is for warming up
                for photo in photos if turn else photos[:4]:
                    for way, seen in zip(ways, times):
                        start = [time.perf_counter()]

                        def lap(part, took=None):
                            now = time.perf_counter()
                            if turn:
                                seen.setdefault(part, []).append((now - start[0]) * 1e3 if took is None else took)
                            start[0] = time.perf_counter()

                        way(photo, lap)
    middle = [{k: statistics.median(v) for k, v in t.items()} for t in times]
    for m in middle:
        m.setdefault("whole", m["picture"] + m["network"] + m["answer"])
    low = min(m["whole"] for m in middle)
    for way, m in zip(ways, middle):
        whole = f"**{m['whole']:.1f}**" if m["whole"] == low else f"{m['whole']:.1f}"
        print(f"| {name} {side}×{side} | {way.name} | {m['picture']:.1f} | {m['network']:.1f} | {m['answer']:.1f} | {whole} |", flush=True)


print(f"{threads} threads, PyTorch {torch.__version__}, ONNX Runtime {ort.__version__}, OpenCV {cv2.__version__}\n")
print("| Network | Program | Decode and prepare | Network | Answer | Whole |\n|---|---|---|---|---|---|")
for job in [("mobilenet_v2", 224, 1000), ("resnet18", 224, 1000), ("resnet50", 224, 1000), ("fcos_resnet18", 512, 80)]:
    if len(sys.argv) < 3 or job[0] in sys.argv[2:]:
        bench(*job)
