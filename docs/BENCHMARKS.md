# Vein benchmarks

## Test conditions

The historical timings below were recorded on 31 December 2026 with four Xeon cores at 2.1 GHz, AVX-512, 16 GB of RAM, Linux, Blood 0.0.28 and Python 3.12. Repeated runs varied by up to 40% on the shared host. These figures predate the 0.0.1 changes.

To repeat them:

```sh
python tools/fetch_pretrained.py    # the photos
blood build vein.native --emit cdylib -o build/libvein.so
blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
blood build vein.cli.main -o build/vein
blood build probe --emit cdylib -o build/libprobe.so
```

## From a photo to an answer

The whole way: read a JPEG, fit it inside the input with a grey border (letterbox), run the network, and turn the output into classes or boxes. The middle of 20 photos from COCO, in milliseconds. `python tools/bench_pipeline.py 4`

| Network | Program | Decode and prepare | Network | Answer | Whole |
|---|---|---|---|---|---|
| MobileNetV2 224×224 | Vein | 4.3 | 18.5 | 0.0 | 22.5 |
| ResNet-18 224×224 | Vein | 4.6 | 75.6 | 0.1 | 78.4 |
| ResNet-50 224×224 | Vein | 4.5 | 138.2 | 0.1 | 143.2 |
| FCOS, ResNet-18 512×512 | Vein | 6.8 | 617.0 | 6.0 | 669.3 |

On one thread, `python tools/bench_pipeline.py 1 mobilenet_v2 resnet18`:

| Network | Program | Decode and prepare | Network | Answer | Whole |
|---|---|---|---|---|---|
| MobileNetV2 224×224 | Vein | 3.9 | 23.4 | 0.0 | 28.1 |
| ResNet-18 224×224 | Vein | 4.2 | 87.3 | 0.1 | 92.7 |

- Vein's "whole" is one call of `predict`; its parts are timed separately and don't add up exactly.
- The detector is FCOS with 80 classes and fresh weights at a low limit, the hardest case for choosing boxes. Until this version Vein sorted every candidate there and took 153 ms; now it keeps the best ones as it goes.

## The network alone

One prepared input of 224×224, fastest of 16 runs, in milliseconds.

Four threads, `python tools/bench_models.py 4`:

| Network | Batch | Vein | Vein with Heme | Vein in WebAssembly |
|---|---|---|---|---|
| MobileNetV2 | 1 | 16.8 | 81.8 | 54.3 |
| MobileNetV3 small | 1 | 8.1 | 34.3 | 19.1 |
| ResNet-18 | 1 | 52.3 | 44.6 | 181.2 |
| ResNet-18 | 8 | 199.9 | 237.2 | – |
| ResNet-50 | 1 | 113.9 | 96.4 | 424.8 |
| ViT-B/16 | 1 | 401.3 | 285.5 | 1727.3 |

One thread, `python tools/bench_models.py 1`:

| Network | Batch | Vein | Vein with Heme | Vein in WebAssembly |
|---|---|---|---|---|
| MobileNetV2 | 1 | 23.0 | 114.4 | 50.8 |
| MobileNetV3 small | 1 | 7.6 | 38.2 | 18.8 |
| ResNet-18 | 1 | 84.4 | 105.9 | 178.3 |
| ResNet-18 | 8 | 640.1 | 719.9 | – |
| ResNet-50 | 1 | 186.1 | 234.2 | 420.6 |
| ViT-B/16 | 1 | 746.2 | 638.6 | 1688.0 |

WebAssembly has one thread and 128-bit vectors, so its columns are the same measurement twice.


## One training step

Forward, backward and AdamW, 4 threads, in milliseconds. "Head" trains only the last layer. `python tools/bench_training.py`

| Network | Side | Batch | Trained | Vein |
|---|---|---|---|---|
| ResNet-18 | 64 | 16 | all | 430.2 |
| ResNet-18 | 64 | 16 | head | 113.8 |
| ResNet-18 | 224 | 8 | all | 1070.0 |
| ResNet-18 | 224 | 8 | head | 267.4 |
| MobileNetV2 | 224 | 8 | all | 901.6 |
| MobileNetV2 | 224 | 8 | head | 151.4 |


## Memory

The most memory a process held while it loaded a network and ran it, in MB. `python tools/bench_memory.py`

| Process | MobileNetV2 | ResNet-50 |
|---|---|---|
| `vein bench`, no Python | **41** | **230** |
| Vein from Python | 90 | 346 |
| Vein in WebAssembly, in Node.js | 118 | 457 |


## Heap allocations

For each run of a network after three to warm up. `python tools/bench_memory.py`

| Network | 1 thread | 4 threads |
|---|---|---|
| MobileNetV2 | **0** | 549 to 651 |
| ResNet-18 | **0** | 80 |
| ResNet-50 | **0** | 145 |
| ViT-B/16 | 1,188 | 411 to 439 |

On several threads, each part of a layer takes its own small buffers, so "no allocation for a frame" is true on one thread and in the browser only. Attention and custom blocks allocate on one thread too.

For the steps around the network, two pictures of different sizes alternate after a warm-up. `blood test cv`, `pytest tests/python/test_preprocess.py`

| Step | Allocations |
|---|---|
| Filters, warps, preparing, augmentation, masks, NMS, box decoding, tracking | 0 |
| Decoding a PNG | 3 |
| Decoding a JPEG | 15 |

The codecs' allocations are inside `image/`, which Vein takes from Blood unchanged.

## Vision, one thread

Greyscale conversion, 5×5 blur and Sobel edges took 0.73–0.76 ms per 1280×720 frame. Run `pytest -s tests/python/test_cv.py -k report_speed`.

## Background loading

Two photos of 640×426 and 586×640 in turns, 100 pictures, same machine. The use of a picture is simulated by adding up its bytes several times. Background loading helps when using a picture takes time too; with nothing to wait for, passing buffers between threads costs more than it saves.

| Passes over each picture | One after the other | Loading in the background |
|---|---|---|
| 0 | **1.72** | 1.95 |
| 5 | 3.81 | **2.64** |
| 10 | 5.96 | **4.20** |
| 20 | 8.11 | **6.84** |

## Size

| | Bytes |
|---|---|
| `vein.wasm`: network, detection, tracking and preparation | 495,011 |
| `libvein.so`: both engines, image codecs and training | 4,915,520 |
| `vein`, the command | 2,733,456 |
| Python wheel, Linux x86-64 | 2,310,610 |
| A trial module with the Heme engine instead | 1,644,931 |


## Pretrained FCOS on COCO photos

The baseline at b199120 and the revised 0.0.1 CPU runtime (Linux x86-64, AMD EPYC 9V74, CPU only) gave identical results. The pretrained
FCOS ResNet-50 checkpoint was evaluated using the first 100 validation image IDs,
with a 256-pixel maximum side and padding to 256×256. Both runs used the reference model’s
preparation and detection decoding, with the network itself running in either
the reference model or Vein. COCO AP at IoU 0.50–0.95 was 0.25535547225493904 for each,
an absolute difference of 0.0. This is a subset inference comparison; full validation
and independent Vein preprocessing/decoding remain to be tested.

The checkpoint and COCO data are not distributed with Vein. To reproduce, place
the official checkpoint at `fcos.pth` and unpack COCO validation images and annotations
in a data directory. Run `python tools/bench_coco.py DATA --count 100 --side 256`
with the Vein SDK and its evaluation dependencies installed.

On the same CPU, MobileNetV2 at 224×224 (batch 1, warmed up,
ten calls) recorded 0 heap allocations per run with one thread and 502.4
allocations per run with four threads using the existing allocation probe.
This is a baseline measurement. The four-thread allocation target is still open.
