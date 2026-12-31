# Benchmarks

How fast, how large and how frugal Vein is next to OpenCV, ONNX Runtime and PyTorch, with the command for every table. Smaller is better everywhere, and the best value of a row or group is **bold**.

## In short

**Vein loses on network speed.** Running a network alone on this processor, ONNX Runtime is 4 to 7 times faster on four threads and 2.6 to 4 times on one. PyTorch is faster in every row too, by up to 4.5 times. PyTorch also trains 2 to 4.5 times faster. If speed on an Intel server decides, use ONNX Runtime; Vein writes ONNX files for it.

**Vein wins on size, memory and what surrounds the network.**

| | Vein | Others |
|---|---|---|
| Choosing boxes for a detector with 1,000 candidates per map | **6.0 ms** | 16.7 ms OpenCV and NumPy, 15.1 ms torchvision |
| Decoding and preparing a photo, 4 threads: level with OpenCV | 4.3 to 6.8 ms | 3.6 to 7.3 ms OpenCV, 21.6 to 31.6 ms torchvision |
| Edges of a 1280×720 frame, 1 thread | **0.73 ms** | 1.55 ms OpenCV |
| Memory for MobileNetV2 from Python | **90 MB** | 105 MB ONNX Runtime, 380 MB PyTorch |
| Library on disk | **4.9 MB** | 76 MB ONNX Runtime, 501 MB PyTorch |
| In a browser, everything included | **0.5 MB** | not measured |

Part of the gap in speed is that this processor has AVX-512, which ONNX Runtime and PyTorch use and Blood 0.0.28's vector library doesn't offer. Another part is threads: Vein's own engine keeps only about two of the four cores busy.

## The machine

All tables: 4 cores of an Intel Xeon at 2.1 GHz with AVX-512, 16 GB, Linux, in a shared data centre, 31 December 2026. Blood 0.0.28, Python 3.12, PyTorch 2.15.0, torchvision 0.29.2, ONNX Runtime 1.32.0, OpenCV 5.1.0, Node.js 22. Nothing else ran during a measurement, but other customers of the data centre did: repeated runs differed by up to 40%, so treat smaller differences as equal. No other processor has been measured.

To repeat them:

```sh
python tools/fetch_pretrained.py    # the photos
blood build vein.native --emit cdylib -o build/libvein.so
blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
blood build vein.cli.main -o build/vein
blood build probe --emit cdylib -o build/libprobe.so
```

## From a photo to an answer

The whole way: read a JPEG, fit it inside the input with a grey border (letterbox), run the network, and turn the output into classes or boxes. The middle of 20 photos from COCO, in milliseconds. The three programs use the same weights. `python tools/bench_pipeline.py 4`

| Network | Program | Decode and prepare | Network | Answer | Whole |
|---|---|---|---|---|---|
| MobileNetV2 224×224 | Vein | 4.3 | 18.5 | 0.0 | 22.5 |
| MobileNetV2 224×224 | OpenCV and ONNX Runtime | 3.6 | 3.0 | 0.1 | **6.7** |
| MobileNetV2 224×224 | PyTorch and torchvision | 24.5 | 25.7 | 0.1 | 50.2 |
| ResNet-18 224×224 | Vein | 4.6 | 75.6 | 0.1 | 78.4 |
| ResNet-18 224×224 | OpenCV and ONNX Runtime | 4.1 | 10.7 | 0.1 | **14.9** |
| ResNet-18 224×224 | PyTorch and torchvision | 24.8 | 39.4 | 0.1 | 64.3 |
| ResNet-50 224×224 | Vein | 4.5 | 138.2 | 0.1 | 143.2 |
| ResNet-50 224×224 | OpenCV and ONNX Runtime | 4.1 | 61.5 | 0.1 | **65.8** |
| ResNet-50 224×224 | PyTorch and torchvision | 31.6 | 68.8 | 0.1 | 100.5 |
| FCOS, ResNet-18 512×512 | Vein | 6.8 | 617.0 | 6.0 | 669.3 |
| FCOS, ResNet-18 512×512 | OpenCV and ONNX Runtime | 7.3 | 220.7 | 16.7 | **244.7** |
| FCOS, ResNet-18 512×512 | PyTorch and torchvision | 21.6 | 224.0 | 15.1 | 260.7 |

On one thread, `python tools/bench_pipeline.py 1 mobilenet_v2 resnet18`:

| Network | Program | Decode and prepare | Network | Answer | Whole |
|---|---|---|---|---|---|
| MobileNetV2 224×224 | Vein | 3.9 | 23.4 | 0.0 | 28.1 |
| MobileNetV2 224×224 | OpenCV and ONNX Runtime | 3.5 | 8.0 | 0.1 | **11.6** |
| MobileNetV2 224×224 | PyTorch and torchvision | 3.5 | 20.7 | 0.1 | 24.3 |
| ResNet-18 224×224 | Vein | 4.2 | 87.3 | 0.1 | 92.7 |
| ResNet-18 224×224 | OpenCV and ONNX Runtime | 3.8 | 27.4 | 0.1 | **31.3** |
| ResNet-18 224×224 | PyTorch and torchvision | 3.7 | 49.4 | 0.1 | 53.2 |

- Vein's "whole" is one call of `predict`; its parts are timed separately and don't add up exactly.
- Vein and torchvision average pixels when they shrink a photo. OpenCV's bilinear resize looks at four pixels only, which is quicker and less exact.
- The detector is FCOS with 80 classes and fresh weights at a low limit, the hardest case for choosing boxes. Until this version Vein sorted every candidate there and took 153 ms; now it keeps the best ones as it goes.
- torchvision's preparation is faster on one thread than on four here.

## The network alone

One prepared input of 224×224, fastest of 16 runs, in milliseconds.

Four threads, `python tools/bench_models.py 4`:

| Network | Batch | Vein | Vein with Heme | Vein in WebAssembly | PyTorch | ONNX Runtime |
|---|---|---|---|---|---|---|
| MobileNetV2 | 1 | 16.8 | 81.8 | 54.3 | 12.8 | **3.9** |
| MobileNetV3 small | 1 | 8.1 | 34.3 | 19.1 | 6.9 | **1.8** |
| ResNet-18 | 1 | 52.3 | 44.6 | 181.2 | 15.9 | **7.5** |
| ResNet-18 | 8 | 199.9 | 237.2 | – | 84.1 | **51.2** |
| ResNet-50 | 1 | 113.9 | 96.4 | 424.8 | 38.5 | **16.4** |
| ViT-B/16 | 1 | 401.3 | 285.5 | 1727.3 | **88.5** | 100.2 |

One thread, `python tools/bench_models.py 1`:

| Network | Batch | Vein | Vein with Heme | Vein in WebAssembly | PyTorch | ONNX Runtime |
|---|---|---|---|---|---|---|
| MobileNetV2 | 1 | 23.0 | 114.4 | 50.8 | 17.3 | **6.9** |
| MobileNetV3 small | 1 | 7.6 | 38.2 | 18.8 | 6.2 | **1.9** |
| ResNet-18 | 1 | 84.4 | 105.9 | 178.3 | 46.4 | **26.2** |
| ResNet-18 | 8 | 640.1 | 719.9 | – | 295.8 | **197.4** |
| ResNet-50 | 1 | 186.1 | 234.2 | 420.6 | 101.9 | **59.6** |
| ViT-B/16 | 1 | 746.2 | 638.6 | 1688.0 | 296.0 | **284.9** |

WebAssembly has one thread and 128-bit vectors, so its columns are the same measurement twice.

"Vein" is the default engine. `engine="heme"` runs the network on [Heme](https://github.com/Cameron-Lyons/heme), which is faster for ResNet-50 and Vision Transformers on several threads and slower for MobileNets. Try both with `vein bench`.

## One training step

Forward, backward and AdamW, 4 threads, in milliseconds. "Head" trains only the last layer. `python tools/bench_training.py`

| Network | Side | Batch | Trained | Vein | PyTorch | Factor |
|---|---|---|---|---|---|---|
| ResNet-18 | 64 | 16 | all | 430.2 | **144.0** | 3.0 |
| ResNet-18 | 64 | 16 | head | 113.8 | **26.5** | 4.3 |
| ResNet-18 | 224 | 8 | all | 1070.0 | **310.3** | 3.4 |
| ResNet-18 | 224 | 8 | head | 267.4 | **80.5** | 3.3 |
| MobileNetV2 | 224 | 8 | all | 901.6 | **239.2** | 3.8 |
| MobileNetV2 | 224 | 8 | head | 151.4 | **68.2** | 2.2 |

Vein's trainer is meant for fine-tuning small networks where PyTorch can't go. An earlier run on the same machine gave factors from 2.8 to 4.5.

## Memory

The most memory a process held while it loaded a network and ran it, in MB. `python tools/bench_memory.py`

| Process | MobileNetV2 | ResNet-50 |
|---|---|---|
| `vein bench`, no Python | **41** | **230** |
| Vein from Python | 90 | 346 |
| ONNX Runtime from Python | 105 | 313 |
| Vein in WebAssembly, in Node.js | 118 | 457 |
| PyTorch | 380 | 530 |

Python with NumPy alone takes 39 MB, and Node.js alone 35 MB. The weights are 14 MB and 102 MB. Vein loses to ONNX Runtime on ResNet-50, because while it loads, the weights exist twice: as read, and in the order its kernels want. Afterwards only the second copy stays.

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

OpenCV has Intel IPP. Grey, 5×5 blur and Sobel edges on a 1280×720 frame. `pytest -s tests/python/test_cv.py -k report_speed`

| | ms |
|---|---|
| vein.cv | **0.73** |
| OpenCV | 1.55 |

Three runs gave 0.73 to 0.76 against 1.55 to 1.76. The output equals OpenCV's byte for byte, except that no single OpenCV call does the last step, so that is compared with the same arithmetic in NumPy. The other filters are checked for equal results, not for speed.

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

Compiled for Linux x86-64 except the first and last. For comparison, the installed folders of ONNX Runtime, PyTorch and OpenCV for Python take 76, 501 and 15 MB; they can do much more. The limit for `vein.wasm` is 500,000 bytes, and a test holds it.
