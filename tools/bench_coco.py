# SPDX-License-Identifier: MIT
"""Compare pretrained FCOS on COCO val2017 in ascending image ID order."""
import argparse
import hashlib
import tempfile
from pathlib import Path

import torch
import torchvision
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from safetensors import safe_open
from safetensors.torch import save_file

import vein


@torch.no_grad()
def evaluate(root, count, side):
    path = root / "fcos.pth"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "99b0c9b7cfb1527d782db86b91d207f00547c792fb4103fc612b651d0a07b9e7":
        raise ValueError("Unexpected FCOS checkpoint")
    model = torchvision.models.detection.fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91,
                                                          min_size=side, max_size=side).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.transform.size_divisible = side
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "net"
        file.write_bytes(vein.reference("fcos_resnet50", 91, (side, side)))
        with safe_open(file, "pt") as f:
            weights = {k: model.state_dict()[k].contiguous() for k in f.keys()}
            meta = f.metadata()
        save_file(weights, file, metadata=meta)
        net = vein.load(file, engine="core")
    print("FCOS loaded", net.input_shape, net.output_shape, flush=True)
    coco = COCO(str(root / "annotations/instances_val2017.json"))
    if count < 1 or count > len(coco.imgs):
        raise ValueError("requested image count outside validation set")
    ids = sorted(coco.imgs)[:count]
    results = [[], []]
    with net:
        for i, key in enumerate(ids):
            with Image.open(root / "val2017" / coco.imgs[key]["file_name"]) as im:
                x = torchvision.transforms.functional.to_tensor(im.convert("RGB"))
            batch, _ = model.transform([x])
            features = list(model.backbone(batch.tensors).values())
            sizes = [a.shape[-2] * a.shape[-1] for a in features]
            anchors = [a.split(sizes) for a in model.anchor_generator(batch, features)]
            raw = torch.from_numpy(net.run(batch.tensors.permute(0, 2, 3, 1).contiguous().numpy())).reshape(1, -1, 96)
            other = dict(zip(("cls_logits", "bbox_regression", "bbox_ctrness"), raw.split([91, 4, 1], 2)))
            for rows, head in zip(results, [model.head(features), other]):
                parts = {k: v.split(sizes, 1) for k, v in head.items()}
                pred = model.postprocess_detections(parts, anchors, batch.image_sizes)
                out = model.transform.postprocess(pred, batch.image_sizes, [x.shape[-2:]])[0]
                boxes = torchvision.ops.box_convert(out["boxes"], "xyxy", "xywh")
                for box, label, score in zip(boxes.tolist(), out["labels"].tolist(), out["scores"].tolist()):
                    rows.append(dict(image_id=key, category_id=label, bbox=box, score=score))
            if i % 10 == 0:
                print(i, [len(r) for r in results], flush=True)
    scores = []
    for rows in results:
        ev = COCOeval(coco, coco.loadRes(rows), "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        scores.append(float(ev.stats[0]))
    print("images", len(ids), "side", side, "torchvision, vein", scores)
    if not (scores[0] > 0 and abs(scores[0] - scores[1]) < 1e-3):
        raise SystemExit("COCO parity failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--side", type=int, default=256)
    args = parser.parse_args()
    evaluate(args.root, args.count, args.side)
