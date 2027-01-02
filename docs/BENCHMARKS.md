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
| `vein.wasm`: network, detection, tracking and preparation | 495,149 |
| `libvein.so`: both engines, image codecs and training | 5,012,248 |
| `vein`, the command | 2,754,976 |
| Python wheel, Linux x86-64 | 2,376,739 |
| A trial module with the Heme engine instead | 1,644,931 |


## Pretrained FCOS on COCO val2017

We evaluated all 5,000 validation images with the pretrained FCOS ResNet-50
checkpoint. Both CPU runs used the same input preparation and detection
decoding. Images were resized to a maximum side of 256 pixels and padded
to 256×256. The evaluation includes each image ID once. Detections were
collected in batches of 25 and scored together over the entire validation set.

| Box AP at IoU 0.50–0.95 | Result |
| --- | ---: |
| Reference | 0.1656066369 |
| Vein | 0.1656066372 |
| Absolute difference | 0.0000000003 |

The reference returned 195,337 detections and Vein 195,336. The AP gap
is below 0.001. This comparison measures the models with shared
preprocessing and decoding. The full run used the CPU library from e073561.
The updated build reproduced every detection on a 25-image replay. No
full-set score for the new binary is claimed.

To reproduce, place the official checkpoint at `DATA/fcos.pth` and unpack
the images and annotations under `DATA/val2017` and `DATA/annotations`.
Run `python tools/bench_coco.py DATA --count 5000 --side 256` with the SDK
and evaluation dependencies installed. Images and weights are not distributed.

### CPU memory measurements

On Linux x86-64, the MobileNetV2 allocation probe used batch one at 224×224,
three warm-up frames and ten measured frames. With four threads, this run
measured 377.2 heap allocations per frame before the changes and zero in
four repeated trials after the changes. The probe counts allocations on
the calling thread. It does not track every worker's heap or OS allocations.
Run `python -m pytest tests/python/test_engines.py -k four_thread` to repeat
the regression check.

Fine-tuning a 32×32 ResNet-18 with rank two, 12 generated RGB pictures,
three classes, batch six and three epochs gave the following whole-process
measurements. These include loading and saving. All three output files were
byte-identical.

| Four-thread run | Minor page faults | Peak RSS (KiB) |
| --- | ---: | ---: |
| Before | 1,084,437 | 284,812 |
| Updated | 963,286 | 282,012 |
| Updated with extra allocator retention | 113,892 | 329,128 |

The first two runs used `MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=131072`.
The third kept the arena limit and used `MALLOC_MMAP_THRESHOLD_=33554432` and
`MALLOC_TRIM_THRESHOLD_=67108864`. This glibc experiment traded higher peak
memory for fewer faults. It is optional. Page faults measure one aspect of
memory activity, and vary with the host and the workload.
