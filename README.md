<div align="center">

<img src="docs/assets/banner.webp" width="100%" alt="Vein: end-to-end computer vision, powered by Blood">

<br>

[quick start](#quick-start) | [manual](docs/manual/00-index.md) | [what works](docs/STATUS.md) | [benchmarks](docs/BENCHMARKS.md) | [model format](docs/FORMAT.md) | [plan](docs/BLUEPRINT.md)

[![ci](https://github.com/welldropp/vein/actions/workflows/ci.yml/badge.svg)](https://github.com/welldropp/vein/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-MIT-green)](#licence)
[![blood](https://img.shields.io/badge/blood-0.0.28-c4183c)](https://github.com/anomalyco/blood)

</div>

# Vein

A computer-vision SDK written in [Blood](https://github.com/anomalyco/blood). Train in PyTorch, fine-tune in PyTorch or Vein, then ship image decoding, the network and what turns its output into an answer as one library for C, Python, Node.js, the browser and the command line.

> **Early stage.** ResNet, MobileNet, Vision Transformers and the FCOS detector run and train today. See [what works](docs/STATUS.md) and [what is planned](docs/BLUEPRINT.md). Blood itself is pre-alpha, so the compiler version is pinned to 0.0.28.

- **One model file.** Vein reads a safetensors file that keeps PyTorch's names and layout, so the same file still loads in PyTorch.
- **Fine-tuning built in.** Frozen layers, new heads and LoRA, with results that load back in PyTorch.
- **Reads and writes ONNX and GGUF** as well.
- **Checked against PyTorch.** Gradients of every layer are tested to 1e-5.
- **Checked against OpenCV.** Filters, thresholds, Canny, morphology, labelling and warps give the same bytes.
- **Made for video.** Filters, preprocessing, detection and tracking make no heap allocation once their buffers have grown.
- **No C dependencies.** Codecs, filters, engines and model reader are all Blood.
- **Same answer everywhere.** One photo gives the same detections from C, Python, WebAssembly and the command line.
- **Small on the web.** The WebAssembly module is 495 KB, detection and tracking included.

See [measured speed, including where Vein is slower](docs/BENCHMARKS.md).

## Quick start

You need [Blood 0.0.28](https://github.com/anomalyco/blood#get-started), Clang 16 or newer, and Python 3.9 or newer.

```sh
git clone https://github.com/welldropp/vein.git && cd vein
git submodule update --init
mkdir -p build
blood build vein.native --emit cdylib -o build/libvein.so    # libvein.dylib on macOS
pip wheel --no-deps -w dist sdk/python
pip install dist/vein_cv-*.whl torch torchvision safetensors
```

> The package is called `vein-cv` and imported as `vein`. It isn't on any package index yet, so install the wheel you built. `pip install vein` installs another project.

**[The manual](docs/manual/00-index.md)** goes on from here, step by step: [a photo to detections](docs/manual/02-quickstart.md) from Python, C, the command line and the browser, [exporting from PyTorch](docs/manual/03-pytorch-to-vein.md), [data and video](docs/manual/04-dataloaders-video.md), [training](docs/manual/05-training-finetuning.md), [WebAssembly](docs/manual/06-webassembly-edge.md) and [a reference](docs/manual/07-api-reference.md). A test runs every block of it. Coding assistants read [llms.txt](docs/llms.txt) and [SKILL.md](docs/SKILL.md).

### Export from PyTorch and run

```python
import torch, torchvision
import vein

model = torchvision.models.mobilenet_v2(weights="DEFAULT")    # or your own trained model
vein.export(model, (3, 224, 224), "mobilenet.safetensors")

images = torch.rand(4, 3, 224, 224)
with vein.load("mobilenet.safetensors") as net:
    scores = net.run(images.permute(0, 2, 3, 1).numpy())    # Vein takes NHWC
```

The exporter raises `ExportError` for a layer Vein can't run yet, rather than write a file that gives different answers. [docs/FORMAT.md](docs/FORMAT.md) lists every layer.

### From a picture to an answer

Store the preparation and the names of the classes in the model file, and every program reads pictures the same way:

```python
steps = "resize 256;crop 224 224;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"
vein.export(model, (3, 224, 224), "mobilenet.safetensors", preprocess=steps, labels=names)

with vein.load("mobilenet.safetensors") as net:
    for item in net.predict("photo.jpg", min_score=0.1):
        print(item.label, item.score, item.box)
```

`predict` finds objects when the model is a detector. For the frames of a video, `net.video(follow=True)` also gives each object a number that stays with it.

### Fine-tune in Python

PyTorch isn't needed for this. The folder has one folder of pictures for each class.

```python
photos = vein.ImageFolder("flowers")
tuner = vein.FineTuner("mobilenet.safetensors", photos.classes)
loader = vein.DataLoader(photos, (224, 224), steps, batch_size=16, vary=("flip", "crop"))
tuner.fit(loader, epochs=3, rate=1e-3)
tuner.save("flowers.safetensors")    # or .onnx, .gguf, .vein
```

### On the command line

```sh
blood build vein.cli.main -o build/vein

build/vein info mobilenet.safetensors
build/vein predict flowers.safetensors photo.jpg
build/vein finetune mobilenet.safetensors flowers/ flowers.safetensors --epochs 3 --vary flip,crop
build/vein train photos/labels.json detector.safetensors --images photos/ --net fcos_resnet18 --size 256
build/vein eval detector.safetensors photos/labels.json --images photos/
build/vein export flowers.safetensors flowers.onnx
build/vein bench flowers.safetensors
```

### Files by name

```python
net = vein.hub.load("mobilenet.safetensors")    # looks in ~/.cache/vein
```

Nothing is downloaded unless you pass `url`, `sha256` and `download=True`. `load` takes safetensors, `.vein`, GGUF and ONNX files.

### From C

```c
#include "vein.h"

/* Writes up to 100 answers for a photo, best first, and returns how many, or -1. */
int look(vein_model model, const uint8_t *photo, size_t photo_len, vein_item items[100]) {
    uint32_t count;
    if (vein_model_predict_file(model, photo, photo_len, 0.3f, items, 100, &count) != VEIN_OK) return -1;
    return (int)count;
}
```

[`examples/c/detect.c`](examples/c/detect.c) is a whole program.

Success is `VEIN_OK`, which is 1, not 0. [`vein.h`](sdk/include/vein.h) explains why.

### In the browser or Node.js

```sh
blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm    # needs wasm-ld
```

```js
import { instantiate } from "./sdk/wasm/vein.mjs";

const vein = await instantiate(wasmBytes);
const net = vein.load(modelBytes);
for (const item of net.predict(context.getImageData(0, 0, width, height))) {
  console.log(item.label, item.score, item.box);
}
net.free();
```

[`sdk/wasm/demo`](sdk/wasm/demo) is a page that finds objects in your camera's picture without sending it anywhere.

### In Blood

```blood
/// Returns one row of scores per image. `pixels` is NHWC.
pub fn score(file: [u8], n: u64, pixels: [f32]) -> Vec<f32> needs { std.tasks.Tasks } fails { vein.Error } {
    provide { vein.NoCustom } {
        let net = vein.Infer.new(vein.Model.load(file)?)
        net.run(n, pixels).to_vec()
    }
}
```

### Fine-tuning in Blood

```blood
/// Teaches a trained network new classes. `pixels` is NHWC. The result loads in PyTorch.
pub fn fine_tune(file: [u8], pixels: [f32], labels: [u32], classes: u64) -> Vec<u8> needs { std.tasks.Tasks } fails { vein.Error } {
    provide { vein.NoCustom } {
        let rng = std.rand.seeded(1)
        let net = vein.Net.load(file)?
        let _ = net.freeze("")
        net.new_head(classes, mut rng)?
        let _ = net.add_lora("", vein.Lora { rank: 8 }, mut rng)?
        let s = vein.State.new(vein.Rule.adamw(0.01), 0.999)
        let size = net.input()
        let shape = vein.Dims.of([labels.len(), size.h, size.w, size.c])
        for _ in 0..100 {
            let t = vein.Tape.new()
            let vars = net.params.record(mut t)
            let x = t.input(shape, pixels.to_vec())
            let y = net.forward(mut t, x, vars)
            let loss = t.cross_entropy(t.flatten(y), labels, 0.0)
            t.backward(loss)
            net.params.keep_stats(t, vars)
            let g = vein.Grads.new()
            g.add(t, vars, 1.0)
            s.optimizer.update(mut net.params, g, 0.001)
        }
        net.to_bytes(.F32)?
    }
}
```

`net.save(s)` writes a `.vein` file to continue from later, and `vein.to_onnx` turns a model file into ONNX.

### A detector

`vein.models` has ResNet, MobileNetV2 and V3, ViT and the FCOS detector, with torchvision's names, so its checkpoints fit.

```blood
/// A detector for your classes, ready to be trained.
pub fn detector(classes: u64) -> vein.Net needs { vein.CustomBlock } fails { vein.Error } {
    vein.Net.load(vein.models.fcos(.Resnet18, vein.models.Scene { classes, height: 512, width: 512 })?)?
}

/// The loss of a batch, to call `backward` on. `objects` has one list per picture.
pub fn loss_of(net: vein.Net, mut t: vein.Tape, x: vein.Var, vars: [vein.Var], objects: [Vec<vein.models.Object>]) -> vein.Var
    needs { std.tasks.Tasks, vein.CustomBlock } fails { vein.Error } {
    let f = vein.models.Fcos.new(net.input(), net.output())?
    let y = net.forward(mut t, x, vars)
    f.loss(mut t, y, objects)?.total
}

/// Puts what is in one picture into `found`, best first.
pub fn detect(f: vein.models.Fcos, mut e: vein.Infer, picture: [f32], mut spare: vein.models.Spare, mut found: vein.cv.Found)
    needs { std.tasks.Tasks, vein.CustomBlock } fails { vein.Error } {
    f.detect(e.run(1, picture), vein.models.Limits {}, mut spare, mut found)?
}
```

For checkpoints trained in torchvision, set `f.offset` to 0.

### Edges on video

```blood
/// Edge strength for each RGB frame. Only the first call allocates.
pub fn next(mut edges: vein.cv.Edges, rgb: [u8], w: u64, h: u64) -> [u8] from { edges } fails { vein.cv.Error } {
    edges.run(rgb, w, h, 3)?
    edges.out.data.view_of()
}
```

### Following objects

```blood
/// What is kept from one frame to the next.
pub struct Watcher { order: Vec<u64>, keep: Vec<u64>, boxes: Vec<vein.cv.Box2>, classes: Vec<u32>, tracker: vein.cv.Tracker }

/// Drops overlapping detections and follows the rest. Report the `tracker.tracks` that are `sure`.
pub fn Watcher.next(mut s: Watcher, boxes: [vein.cv.Box2], scores: [f32], classes: [u32]) fails { vein.cv.Error } {
    vein.cv.nms_by_class(boxes, scores, classes, 0.5, mut s.order, mut s.keep)?
    s.boxes.clear()
    s.classes.clear()
    for i in s.keep {
        s.boxes.push(boxes[i])
        s.classes.push(classes[i])
    }
    s.tracker.next(s.boxes, s.classes)?
}
```

### What `vein.cv` holds

| Job | Files in `cv/` |
|---|---|
| Grey, blur, median, Sobel, threshold, equalisation, erode, dilate, Canny, connected regions | `filter`, `point`, `morph`, `canny`, `label` |
| Resize, affine and perspective warps | `resize`, `warp` |
| Picture file to network input | `preprocess` |
| Box decoding, IoU to CIoU, NMS, Soft-NMS, COCO mAP | `detect`, `score` |
| Kalman filter and SORT tracking | `track` |
| COCO, YOLO, Pascal VOC, CSV, JSON lines, folders and tar shards | `data/dataset`, `data/text` |
| Flip, crop, resize, colour, MixUp and Mosaic, with boxes and masks | `data/augment`, `data/mask` |
| Preparing the next batch in the background | `data/prefetch` |

To use your own architecture, write a `layer` for `vein.CustomBlock`. A block built from tape operations gets its gradients for free; [`examples/custom_block`](examples/custom_block) has a complete one, with a gradient check, a fine-tuning loop and a template for your own repository.

## PyTorch and Vein together

| Job | Use |
|---|---|
| Training large models on GPUs | PyTorch |
| Moving weights | safetensors |
| Decoding images, inference, small-scale training on a CPU | Vein |
| Shipping to C, Python, Node.js and browsers | Vein |

There is no GPU support yet; [GPU_HANDOVER.md](docs/GPU_HANDOVER.md) is the plan. On a CPU, ONNX Runtime and PyTorch run networks faster than Vein: see [the benchmarks](docs/BENCHMARKS.md).

## Development

```sh
blood check && blood test
pip install torch torchvision numpy safetensors pillow==13.0.0 opencv-python-headless==5.1.0.95 pycocotools pytest setuptools wheel onnx onnxruntime onnxscript gguf
python -m pytest tests/python    # the browser tests also need Node.js and Playwright
scripts/verify_release.sh
```

## Licence

Vein is licensed under the [MIT License](LICENSE). Unless you say otherwise, any contribution you submit is licensed the same way.

The `image/` directory comes from the Blood project and `third_party/heme` from Heme; both are MIT too. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists everything else.
