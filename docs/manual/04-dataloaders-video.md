# 4. Data loaders and video

Pictures go into training through a `DataLoader`, and into a model one by one or as a video. This page uses the pictures and the detector from the [quick start](02-quickstart.md). If you skipped it:

```sh
python examples/shapes.py build/shapes
python examples/detector.py build/shapes build/detector.safetensors
```

## 1. Folders of pictures

One folder for each class:

```python
import numpy as np, vein

photos = vein.ImageFolder("build/shapes/sorted")
print(len(photos), photos.classes)

steps = "resize 64 64;mean 0.5;std 0.5"
loader = vein.DataLoader(photos, (64, 64), steps, batch_size=16)
for images, labels in loader:
    print(images.shape, images.dtype, labels.dtype)
```

```text
48 ['bar', 'box']
(16, 64, 64, 3) float32 uint32
(16, 64, 64, 3) float32 uint32
(16, 64, 64, 3) float32 uint32
```

`steps` is written as in a model file: [all of them](../FORMAT.md#preparing-pictures). They must end at the size you give. Several threads decode and prepare; you always get the same order for the same `seed`, and a new order in every pass.

## 2. COCO labels

For a detector you get a list with one array of boxes for each picture instead of labels. Its columns are left, top, right, bottom and class, in pixels of the prepared picture.

```python
data = vein.CocoObjects("build/shapes/labels.json", "build/shapes/photos")
loader = vein.DataLoader(data, (128, 128), "letterbox 128 128 114;mean 0.5;std 0.25", batch_size=4, seed=1)
images, objects = next(iter(loader))
print(images.shape, len(objects), objects[0].shape, data.classes)
```

```text
(4, 128, 128, 3) 4 (2, 5) ['box', 'bar']
```

## 3. YOLO, Pascal VOC or anything else

A `DataLoader` takes any list of pictures with their targets, so a few lines read another kind of label. In YOLO's text files each line is a class and a box, as centre and size in parts of the picture:

```python
from pathlib import Path

def read_yolo(picture):
    w, h = vein.Library().image_size(picture.read_bytes())
    rows = np.loadtxt(picture.with_suffix(".txt"), ndmin=2).reshape(-1, 5)
    c, x, y, bw, bh = rows.T
    return np.stack([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h, c], 1)

folder = Path("build/yolo")
folder.mkdir(exist_ok=True)
(folder / "a.png").write_bytes(Path("build/shapes/photos/000.png").read_bytes())
(folder / "a.txt").write_text("0 0.5 0.5 0.25 0.5\n")

samples = [(p, read_yolo(p)) for p in sorted(folder.glob("*.png"))]
images, objects = next(iter(vein.DataLoader(samples, (120, 160), "resize 120 160;mean 0;std 1")))
print(objects[0].tolist())
```

```text
[[60.0, 30.0, 100.0, 90.0, 0.0]]
```

Vein's own readers for YOLO, Pascal VOC, CSV, JSON lines and tar shards are part of its Blood library; see step 7.

## 4. Random changes

`vary` changes the pictures a little each time, boxes included:

```python
loader = vein.DataLoader(photos, (64, 64), steps, batch_size=16, vary=("flip", "crop", "colour"), workers=4, ahead=2)
images, labels = next(iter(loader))
```

| Setting | Meaning |
|---|---|
| `vary` | `"flip"`: left and right; `"crop"`: a random part; `"colour"`: brightness, contrast, saturation |
| `workers` | Threads. The default is one for each processor core, 8 at most |
| `ahead` | Batches prepared while you use the current one |
| `drop_last` | Leaves out a last batch that isn't full |

If you flip, make sure that left and right mean nothing in your task.

## 5. Video

`predict` is right for single pictures. For a stream, open a video: it keeps its buffers, so nothing new is allocated for a frame once the first few are through, and it can follow objects.

```python
def frame(t):
    pixels = np.full((120, 160, 3), 110, np.uint8)
    pixels[20:56, 10 + 4 * t:50 + 4 * t] = (230, 40, 30)    # a red box that moves right
    return pixels

with vein.load("build/detector.safetensors") as net, net.video(follow=True) as video:
    for t in range(8):
        found = [item for item in video.next(frame(t), min_score=0.3) if item.label == "box"]
    print(found[0].track > 0, 30 < found[0].box[0] < 46)
```

```text
True True
```

`track` stays with an object from frame to frame. It is 0 until the object has been seen a few times. Frames are RGB or RGBA; OpenCV gives BGR, so turn them round:

<!-- not run: needs a camera -->
```python
import cv2

camera = cv2.VideoCapture(0)
with vein.load("build/detector.safetensors") as net, net.video(follow=True) as video:
    while True:
        ok, bgr = camera.read()
        if not ok:
            break
        for item in video.next(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)):
            print(item.track, item.label, item.box)
```

## 6. Video from C

`VeinVideoHandle` is the same thing. The buffers are yours, and libvein keeps the rest between frames.

```c
/* build/video.c */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vein.h"

enum { W = 160, H = 120 };

int main(void) {
    FILE *f = fopen("build/detector.safetensors", "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    size_t size = (size_t)ftell(f);
    rewind(f);
    uint8_t *file = malloc(size);
    if (!file || fread(file, 1, size, f) != size) return 1;
    fclose(f);

    vein_model model;
    VeinVideoHandle video;
    if (vein_model_load(file, size, &model) != VEIN_OK) return 1;
    free(file);
    if (vein_video_open(model, 1, &video) != VEIN_OK) return 1;

    static uint8_t rgb[W * H * 3];
    vein_item items[50];
    uint32_t count = 0;
    for (int t = 0; t < 8; t++) {
        memset(rgb, 110, sizeof rgb);
        for (int y = 20; y < 56; y++)
            for (int x = 10 + 4 * t; x < 50 + 4 * t; x++)
                memcpy(rgb + (y * W + x) * 3, (uint8_t[]){230, 40, 30}, 3);
        if (vein_video_next(video, rgb, sizeof rgb, W, H, 3, 0.3f, items, 50, &count) != VEIN_OK) return 1;
    }
    printf("class %u, followed: %s\n", (unsigned)items[0].class_id, items[0].track ? "yes" : "no");
    vein_video_free(video);
    vein_model_free(model);
    return 0;
}
```

```sh
clang -std=c11 -Isdk/include build/video.c build/libvein.so -Wl,-rpath,"$PWD/build" -o build/video
build/video
```

```text
class 0, followed: yes
```

"Nothing allocated" holds for the whole stream on one thread (`BLOOD_THREADS=1`). On several threads the network itself still takes small buffers for each layer; [BENCHMARKS.md](../BENCHMARKS.md) counts them.

## 7. MixUp, Mosaic and the other readers

These are part of `vein.cv`, for programs written in Blood. This one uses the project from [step 8 of the installation](01-installation.md#8-use-it-from-blood):

```blood
// build/myapp/app/labels.blood
namespace app.labels

/// Two flat pictures with a box from a YOLO file each, joined in three ways.
pub fn main() needs { std.sys.Stdio } fails { vein.cv.Error, std.sys.IoError } {
    let (a, b) = (scene(200)?, scene(40)?)
    let joined = a.clone()
    joined.mix(b, 0.75)?
    std.sys.Stdio.write_out("MixUp: value ${joined.image.data[0]}, weights ${joined.weights}\n")?

    let (tool, out) = (vein.cv.Augment.new(), vein.cv.Scene.new())
    tool.mosaic([a.clone(), b.clone(), b.clone(), a.clone()], 64, 64, 32, 32, 114, 0.2, mut out)?
    std.sys.Stdio.write_out("Mosaic: ${out.image.w} x ${out.image.h}, ${out.boxes.len()} boxes\n")?
}

priv fn scene(value: u8) -> vein.cv.Scene fails { vein.cv.Error } {
    let s = vein.cv.Scene.new()
    s.image.fit(32, 32, 3)?
    for v in mut s.image.data { v = value }
    for l in vein.cv.read_yolo("0 0.5 0.5 0.5 0.5\n", 32, 32)? { s.add(l.box, l.class) }
    s
}
```

```sh
(cd build/myapp/app && blood pkg add ../vein/cv)
(cd build/myapp && blood run app.labels.main)
```

```text
...MixUp: value 160, weights [0.75, 0.25]
Mosaic: 64 x 64, 4 boxes
```

| Function | Reads |
|---|---|
| `read_yolo(text, w, h)` | one YOLO text file |
| `read_voc(xml, mut names)` | one Pascal VOC file |
| `read_coco(json)` | a COCO file, with outlines and masks |
| `read_csv(text)`, `read_jsonl(text)`, `read_folders(paths)` | whole sets |
| `Tar.new(bytes)` | shards of pictures with labels |

## If something goes wrong

| You see | Do this |
|---|---|
| `no pictures in the folders of ...` | `ImageFolder` needs a folder for each class inside the one you name |
| `vein_image_load: ... (status -4)` | A step in `steps` is misspelled, or they don't end at the size you gave |
| `... is outside the picture folder` | A path in the COCO file leads out of the folder. Vein refuses to follow it |
| Loading is slower than training | More `workers`, or store smaller pictures: decoding takes most of the time |
| Every `track` is 0 | Open the video with `follow=True`; an object gets its number after a few frames |

Next: [Training and fine-tuning](05-training-finetuning.md)
