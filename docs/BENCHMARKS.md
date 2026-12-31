# Benchmarks

Machine: 2 cores of an Intel Xeon at 2.1 GHz (shared), Linux, Blood 0.0.28, PyTorch 2.16, OpenCV 5.0, 31 December 2026. Fastest run, in milliseconds; other runs differed by up to about 25%.

## Inference, two threads

Two convolution, ReLU and pooling blocks, then a linear layer. `pytest tests/python/test_engines.py`

| Input | Batch | PyTorch | Vein, core engine | Vein, Heme engine |
|---|---|---|---|---|
| 1×28×28 | 1 | 0.08 | 0.10 | **0.03** |
| 1×28×28 | 64 | **2.75** | 7.21 | 5.21 |
| 3×64×64 | 1 | 1.48 | 3.02 | **1.24** |
| 3×64×64 | 64 | **48.76** | 130.67 | 86.56 |
| 3×224×224 | 1 | **10.16** | 26.19 | 12.40 |

`libvein` uses the core engine today; switching it is the next milestone.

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
| `vein.wasm`, core engine | 252,831 |
| A trial module with the Heme engine instead | 1,644,931 |
