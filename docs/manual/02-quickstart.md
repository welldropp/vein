# 2. Quick start: a photo to detections

The same model and the same photo, from Python, the command line, C and the browser. The answers are the same everywhere.

You need the library, the wheel with PyTorch, and the command from [Installation](01-installation.md). For the browser you also need `vein.wasm`.

## 1. A photo and a model

So that nothing has to be downloaded, make some pictures and a small detector. This takes under a minute.

```sh
python examples/shapes.py build/shapes
python examples/detector.py build/shapes build/detector.safetensors
```

```text
24 photos with labels, and 24 pictures of each kind, in build/shapes
loss ... wrote build/detector.safetensors
```

Each photo shows a red box and a blue bar on grey noise. [`examples/detector.py`](../../examples/detector.py) defines the network in PyTorch, exports it, and trains it with Vein. Your own network works the same way: [page 3](03-pytorch-to-vein.md).

## 2. From Python

```python
# build/find.py
import sys
import vein

with vein.load("build/detector.safetensors") as net:
    for item in net.predict(sys.argv[1], min_score=0.3):
        left, top, right, bottom = item.box
        print(f"{item.label} {item.score:.2f}  {left:.0f} {top:.0f} {right:.0f} {bottom:.0f}")
```

```sh
python build/find.py build/shapes/photos/000.png
```

```text
box 0.8...  117 2 157 38
bar 0.7...  47 80 103 102
```

The numbers are the left, top, right and bottom edge, in pixels of the photo. `predict` also takes the bytes of a file, or an array of pixels as (height, width, 3).

You never said how to resize the picture or what class 0 means: the model file does.

```python
import vein

with vein.load("build/detector.safetensors") as net:
    print(net.preprocess)
    print(net.labels, net.input_shape)
```

```text
letterbox 128 128 114;mean 0.5;std 0.25
['box', 'bar'] (128, 128, 3)
```

## 3. From the command line

```sh
build/vein predict build/detector.safetensors build/shapes/photos/000.png --min-score 0.3
```

```text
build/shapes/photos/000.png: 2 answers
  0.8...  box  at 11... ... ... ...
  0.7...  bar  at 4... ... ... ...
```

`--json` prints one line of JSON for each photo, for other programs. To score a detector on labelled pictures:

```sh
build/vein eval build/detector.safetensors build/shapes/labels.json --images build/shapes/photos
```

```text
pictures  24
AP        ...   (IoU 0.50 to 0.95)
...
```

The highest AP is 1. These are the pictures it was trained on, so the score only says that training worked.

## 4. From C

[`examples/c/detect.c`](../../examples/c/detect.c) is a whole program with every check. The core of it:

```c
/* build/find.c */
#include <stdio.h>
#include <stdlib.h>
#include "vein.h"

static uint8_t *read_all(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) exit(1);
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    rewind(f);
    uint8_t *data = malloc(*size);
    if (!data || fread(data, 1, *size, f) != *size) exit(1);
    fclose(f);
    return data;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    size_t model_size, photo_size;
    uint8_t *file = read_all(argv[1], &model_size), *photo = read_all(argv[2], &photo_size);

    vein_model model;
    vein_item items[100];
    uint32_t count = 0;
    if (vein_model_load(file, model_size, &model) != VEIN_OK) return 1;
    if (vein_model_predict_file(model, photo, photo_size, 0.3f, items, 100, &count) != VEIN_OK) return 1;
    for (uint32_t i = 0; i < count; i++)
        printf("class %u  %.2f  %.0f %.0f %.0f %.0f\n", (unsigned)items[i].class_id, items[i].score,
               items[i].x0, items[i].y0, items[i].x1, items[i].y1);

    vein_model_free(model);
    free(file);
    free(photo);
    return 0;
}
```

```sh
clang -std=c11 -Isdk/include build/find.c build/libvein.so -Wl,-rpath,"$PWD/build" -o build/find
build/find build/detector.safetensors build/shapes/photos/000.png
```

```text
class 0  0.8...  117 2 157 38
class 1  0.7...  47 80 103 102
```

Success is `VEIN_OK`, which is 1. Write `!= VEIN_OK`, never `if (status)`: 0 means that something went badly wrong.

## 5. In the browser

```html
<!-- build/find.html -->
<!doctype html>
<meta charset="utf-8">
<title>Vein</title>
<input type="file" id="photo" accept="image/*"><br>
<canvas id="view"></canvas>
<pre id="answer"></pre>
<script type="module">
  import { instantiate } from "../sdk/wasm/vein.mjs";

  const bytes = async (url) => new Uint8Array(await (await fetch(url)).arrayBuffer());
  const net = (await instantiate(await bytes("vein.wasm"))).load(await bytes("detector.safetensors"));

  photo.onchange = async () => {
    const picture = await createImageBitmap(photo.files[0]);
    view.width = picture.width;
    view.height = picture.height;
    const canvas = view.getContext("2d");
    canvas.drawImage(picture, 0, 0);
    const found = net.predict(canvas.getImageData(0, 0, view.width, view.height), { minScore: 0.3 });
    for (const { box: [left, top, right, bottom] } of found) canvas.strokeRect(left, top, right - left, bottom - top);
    answer.textContent = found.map((i) => `${i.label} ${i.box.map(Math.round).join(" ")}`).join("\n");
  };
</script>
```

Serve this folder, because browsers don't load modules from files:

<!-- not run: stays running -->
```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open <http://127.0.0.1:8000/build/find.html> and choose `build/shapes/photos/000.png`. The page shows the photo with two frames, and below it:

```text
box 117 2 157 38
bar 47 80 103 102
```

The photo doesn't leave your computer: the network runs in the page.

## If something goes wrong

| You see | Do this |
|---|---|
| No answers | Lower `min_score`. Without one, the limit in the model file counts |
| `vein_model_predict: ... (status -4)` | The file doesn't say how to prepare pictures. Export with `preprocess=` |
| `can't open` or `No such file` | Run the commands in the folder `vein` |
| `error while loading shared libraries: libvein.so` | Keep the `-Wl,-rpath` part, or set `LD_LIBRARY_PATH` |
| Colours seem to confuse the model | Arrays must be RGB. OpenCV gives BGR |

Next: [From PyTorch to Vein](03-pytorch-to-vein.md)
