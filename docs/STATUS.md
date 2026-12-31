# Status

Update this file whenever something starts or stops working. Every line names the command that proves it.

Checked on 31 December 2026: Linux x86-64, 4 cores of an Intel Xeon at 2.1 GHz, Blood 0.0.28, PyTorch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0, Pillow 13.0.0, pycocotools 2.0.11, Node.js 22.

Every test also passes on GitHub's Linux machines, except the two that need downloaded photos and are skipped there: `.github/workflows/ci.yml`.

## Networks

| Works | Proof |
|---|---|
| Vein's 507 Blood tests: image codecs (471), vision, engines, model reader, custom block gradients | `blood test` (also runs Heme's own) |
| Gradients of the MNIST network within 1e-5 of PyTorch | `pytest tests/python/test_gradients.py` |
| MNIST after two epochs of training: 98.44% (97.92% after one), about 6,030 images per second | `app/`, run by hand with the dataset |
| ResNet-18 and MobileNetV2 with **pretrained weights** on 100 COCO photos: every top class as PyTorch. Largest difference, relative to the largest output: 1.6e-5 with the core engine, 2.3e-5 with Heme | `python tools/fetch_pretrained.py`, then `pytest tests/python/test_pretrained.py` |
| ResNet-18 and 50, MobileNetV2 and V3, VGG-11, SqueezeNet, DenseNet-121 and a small Vision Transformer, exported with `torch.fx`: both engines within 1e-4 of PyTorch, relative to the largest output | `pytest tests/python/test_export.py` |
| The exporter refuses what Vein can't reproduce; 3,000 damaged network descriptions are refused or run, and none traps | same |
| F16 and BF16 files; 300 damaged model files are refused without a trap; `vein.h` agrees with the compiler's header | `pytest tests/python/test_bridge.py` |
| Both engines within 1e-5 of PyTorch | `pytest tests/python/test_engines.py` |
| WebAssembly module, 367,761 bytes, same answers in Node.js | `pytest tests/python/test_wasm.py` |

## Vision

Sizes include 1x1, 1xN, Nx1 and odd ones; contents are random, extreme and flat. "Equal" means byte for byte.

| Works | Proof |
|---|---|
| Grey, Gaussian blur, median, Sobel, thresholds, Otsu, histogram, equalisation, erode, dilate, Canny, connected components, affine and perspective warps equal OpenCV | `pytest tests/python/test_cv.py` |
| Picture file to network input (`vein.pre`): resize, letterbox, crop, channel order, mean and std equal torchvision on Pillow | `pytest tests/python/test_preprocess.py` |
| IoU, GIoU, DIoU, CIoU, class-aware NMS as torchvision; mAP and its 11 companions as pycocotools, limit 1e-4; Kalman filter as OpenCV; assignment as exhaustive search; SORT keeps its numbers through crossings and gaps | `pytest tests/python/test_detect.py` |
| COCO labels and masks equal pycocotools; Pascal VOC, CSV, tar and folders as Python's own readers and `ImageFolder`; YOLO and JSON lines | `pytest tests/python/test_data.py` |
| Flip, crop, resize and colour equal torchvision or Pillow, with boxes and masks moved along; MixUp and Mosaic as the same arithmetic in NumPy | same |
| 5,000 damaged label files and 9,000 damaged archives are refused or read, and none traps | `blood test cv`, `pytest tests/python/test_data.py` |
| Every filter, preprocessing, augmentation, detection and tracking stage allocates nothing once its buffers have grown, and a used buffer gives the answer of a fresh one | `blood test cv` |
| The next batch is prepared on another thread with two buffers that go back and forth | `blood test cv` |
| The edge pipeline takes less time than single-threaded OpenCV; see `BENCHMARKS.md` | `pytest -s tests/python/test_cv.py -k report_speed` |

## Not checked here

- macOS, Windows, arm64, browsers and any GPU.
- Speed of the filters outside the edge pipeline, and speed on arm64.
- mAP of a real detector. The scores are compared on made-up boxes; reference detectors come with M4.

## Known limits

- **Decoding still allocates**: 3 times per PNG and 15 per JPEG, inside Blood's codecs in `image/`. Changing that means rewriting them.
- Results equal OpenCV's own code. Builds with Intel IPP round a few warped pixels differently, so the tests switch IPP off; the speed test leaves it on.
- Preprocessing equals Pillow 13. Older versions run the two resize passes in another order for some shapes.
- COCO masks stored as compressed strings are not read; outlines and plain run lengths are.
- `prefetch` can't be called directly inside a loop with Blood 0.0.28. Put one pass over the data in its own function.
- Heme stops on matrices with more than 1,000,000 columns, so Vein gives it large batches in slices.
- `raster`, `ndimage` and `skimage` from blood-numerics could not be opened from here, so the filters are Vein's own.
- ONNX Runtime is 2 to 3 times faster; see `BENCHMARKS.md`.
- C and Python reach image decoding, preparing and networks. The rest of `vein.cv` is for Blood programs until C interface 1.0 (M5).
- Training on the tape covers same-size convolution, ReLU, 2x2 max pooling, linear layers and custom blocks. The other layers run but don't train yet.
- A model has one input and one output. A detector with several outputs must join them first.
- `VEIN_E_HANDLE` doesn't distinguish a freed model from a busy one.
