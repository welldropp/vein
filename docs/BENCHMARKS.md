# Benchmarks

Fastest run, in milliseconds, Linux, Blood 0.0.28, 31 December 2026. Each section names its machine.

## Real networks, two threads

Machine: 2 cores of an Intel Xeon at 2.1 GHz (shared), PyTorch 2.16. Other runs differed by up to about 25%.

224×224 images, random weights. `python tools/bench_models.py 2`

| Network | Batch | Vein core | Vein with Heme | PyTorch | ONNX Runtime |
|---|---|---|---|---|---|
| MobileNetV2 | 1 | 14.4 | 88.4 | 17.2 | **6.2** |
| MobileNetV3 small | 1 | 6.3 | 30.3 | 8.2 | **2.8** |
| ResNet-18 | 1 | 44.5 | 65.3 | 28.7 | **17.1** |
| ResNet-18 | 8 | 288.0 | 419.5 | 162.0 | **113.6** |
| ResNet-50 | 1 | 96.2 | 146.6 | 65.7 | **31.9** |
| ViT-B/16 | 1 | 344.1 | 413.6 | 193.8 | **177.7** |

ONNX Runtime 1.29 is the fastest on every row, by 2 to 3 times over Vein. Part of the gap is that this processor has AVX-512, which ONNX Runtime and PyTorch use and Blood 0.0.28's vector library doesn't offer. Limited to AVX2, PyTorch took 15.5 (MobileNetV2), 32.7 (ResNet-18), 81.3 (ResNet-50) and 192 ms (ViT-B/16).

The core engine is the default because it beat Heme on every row.

## One training step

Machine: 4 cores of an Intel Xeon at 2.1 GHz (shared), PyTorch 2.15, 4 threads each. Forward, backward and AdamW, in milliseconds. "Head" trains only the last layer. `python tools/bench_training.py`

| Network | Side | Batch | Trained | Vein | PyTorch |
|---|---|---|---|---|---|
| ResNet-18 | 64 | 16 | all | 341.8 | **82.3** |
| ResNet-18 | 64 | 16 | head | 88.3 | **19.6** |
| ResNet-18 | 224 | 8 | all | 970.7 | **274.1** |
| ResNet-18 | 224 | 8 | head | 255.9 | **88.2** |
| MobileNetV2 | 224 | 8 | all | 908.6 | **217.8** |
| MobileNetV2 | 224 | 8 | head | 181.4 | **63.8** |

PyTorch is 3 to 4.5 times faster. Vein's trainer is meant for fine-tuning small networks where PyTorch can't go.

## WebAssembly, one thread

Same machine, Node.js 22, 128-bit SIMD. One picture through the network: MobileNetV2 at 224×224 takes 38.9 ms, FCOS on ResNet-18 at 256×256 takes 681.6 ms. Repeated runs were up to twice as slow when the machine was busy.

## Vision, one thread

Machine: 4 cores of an Intel Xeon at 2.1 GHz (shared), OpenCV 5.1.0 with Intel IPP. Grey, 5×5 blur and Sobel edges on a 1280×720 frame. `pytest -s tests/python/test_cv.py -k report_speed`

| | Time |
|---|---|
| vein.cv | **0.73** |
| OpenCV | 1.55 |

Two runs gave 0.73 and 0.76 against 1.55 and 1.62. The output equals OpenCV's byte for byte, except that no single OpenCV call does the last step, so that is compared with the same arithmetic in NumPy. The other filters are checked for equal results, not for speed.

## Heap allocations per frame

Two pictures of different sizes alternate, after a warm-up. `blood test cv`, `pytest tests/python/test_preprocess.py`

| Stage | Allocations |
|---|---|
| Filters, warps, preparing, augmentation, masks, NMS, box decoding, tracking | 0 |
| Decoding a PNG | 3 |
| Decoding a JPEG | 15 |
| A network of convolutions and linear layers, on one thread, as in the browser | 0 |
| MobileNetV2 on 4 threads | 547 |
| ResNet-18 on 4 threads | 79 |

The codecs' allocations are inside `image/`, which Vein takes from Blood unchanged. On several threads, each part of a layer takes its own small buffers. Attention and custom blocks also allocate on one thread.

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
| `vein.wasm`, core engine, detection and tracking | 493,224 |
| `libvein.so`, both engines, image codecs and training | 4,916,736 |
| `vein`, the command | 2,733,136 |
| Python wheel, Linux x86-64 | 2,310,664 |
| A trial module with the Heme engine instead | 1,644,931 |
