# SPDX-License-Identifier: MIT
"""Makes a small data set to try Vein with, so that nothing has to be downloaded.

    python examples/shapes.py shapes

`shapes/photos` holds noisy pictures with a red box and a blue bar in each, `shapes/labels.json` says
where they are, in COCO's format, and `shapes/sorted` has one folder of pictures for each kind.
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

KINDS = {"box": (40, 36, (230, 40, 30)), "bar": (56, 22, (30, 60, 230))}  # width, height, colour


def png(pixels: np.ndarray) -> bytes:
    h, w, _ = pixels.shape
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    parts = [(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(rows)), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(struct.pack(">I", len(d)) + n + d + struct.pack(">I", zlib.crc32(n + d)) for n, d in parts)


def picture(rng, kinds, w=160, h=120):
    """The pixels, and the box of each kind as left, top, width, height."""
    pixels, boxes = rng.integers(90, 130, (h, w, 3), np.uint8), []
    for i, kind in enumerate(kinds):
        bw, bh, colour = KINDS[kind]
        x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h // len(kinds) - bh)) + i * h // len(kinds)
        pixels[y:y + bh, x:x + bw] = colour
        boxes.append([x, y, bw, bh])
    return pixels, boxes


def main(root: str, count: int = 24) -> None:
    rng, root = np.random.default_rng(0), Path(root)
    images, notes = [], []
    (root / "photos").mkdir(parents=True, exist_ok=True)
    for i in range(count):
        pixels, boxes = picture(rng, list(KINDS))
        name = f"{i:03}.png"
        (root / "photos" / name).write_bytes(png(pixels))
        images.append({"id": i, "file_name": name, "width": pixels.shape[1], "height": pixels.shape[0]})
        notes += [{"id": len(notes) + k, "image_id": i, "category_id": k, "bbox": b, "area": b[2] * b[3], "iscrowd": 0} for k, b in enumerate(boxes)]
    kinds = [{"id": k, "name": name} for k, name in enumerate(KINDS)]
    (root / "labels.json").write_text(json.dumps({"images": images, "annotations": notes, "categories": kinds}))
    for kind in KINDS:
        (root / "sorted" / kind).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (root / "sorted" / kind / f"{i:03}.png").write_bytes(png(picture(rng, [kind])[0]))
    print(f"{count} photos with labels, and {count} pictures of each kind, in {root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python examples/shapes.py FOLDER")
    main(sys.argv[1])
