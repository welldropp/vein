# Benchmarks

Machine: 2 cores of an Intel Xeon at 2.1 GHz (shared), Linux, Blood 0.0.28, PyTorch 2.16, OpenCV 5.0, 31 December 2026. Fastest run, in milliseconds; other runs differed by up to about 25%.

## Real networks, two threads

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

## Vision, one thread

Grey, 5×5 blur and Sobel edges on a 1280×720 frame. `pytest tests/python/test_cv.py`

| | Time | Heap allocations per frame after the first |
|---|---|---|
| vein.cv | 4.52 | 0 (`blood test cv`) |
| OpenCV | **1.95** | not measured |

The output equals OpenCV's byte for byte, except that no single OpenCV call does the last step, so that is compared with the same arithmetic in NumPy.

Zero allocations covers these filters only. Decoding and resizing an image still allocate.

## Size

| | Bytes |
|---|---|
| `vein.wasm`, core engine | 366,963 |
| `libvein.so`, both engines and image codecs | 4,245,352 |
| A trial module with the Heme engine instead | 1,644,931 |
