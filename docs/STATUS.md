# Status

Update this file whenever something starts or stops working. Every line names the command that proves it.

Checked on 31 December 2026: Linux x86-64, 4 cores of an Intel Xeon at 2.1 GHz, Blood 0.0.28, PyTorch 2.15.0, torchvision 0.29.2, OpenCV 5.1.0, Pillow 13.0.0, pycocotools 2.0.11, Node.js 22.

Every test also passes on GitHub's Linux machines, except the two that need downloaded photos and are skipped there: `.github/workflows/ci.yml`.

## Networks

| Works | Proof |
|---|---|
| 114 Blood tests of Vein's own code: vision, engines, model reader, trainer, reference networks, command line, custom block gradients | `blood test` (also runs the 471 tests that came with the image codecs, and Heme's 676) |
| Gradients of the MNIST network within 1e-5 of PyTorch | `pytest tests/python/test_gradients.py` |
| MNIST after two epochs of training: 98.38% (97.90% after one), about 12,000 images per second | `app/`, run by hand with the dataset |
| ResNet-18 and MobileNetV2 with **pretrained weights** on 100 COCO photos: every top class as PyTorch. Largest difference, relative to the largest output: 1.6e-5 with the core engine, 2.3e-5 with Heme | `python tools/fetch_pretrained.py`, then `pytest tests/python/test_pretrained.py` |
| ResNet-18 and 50, MobileNetV2 and V3, VGG-11, SqueezeNet, DenseNet-121 and a small Vision Transformer, exported with `torch.fx`: both engines within 1e-4 of PyTorch, relative to the largest output | `pytest tests/python/test_export.py` |
| The exporter refuses what Vein can't reproduce; 3,000 damaged network descriptions are refused or run, and none traps | same |
| F16 and BF16 files; 300 damaged model files are refused without a trap; `vein.h` agrees with the compiler's header | `pytest tests/python/test_bridge.py` |
| Both engines within 1e-5 of PyTorch | `pytest tests/python/test_engines.py` |
| WebAssembly module, 495,011 bytes, same answers in Node.js | `pytest tests/python/test_wasm.py` |

## C, Python, browser and command line

| Works | Proof |
|---|---|
| **One photo gives the same detections** from C, Python, WebAssembly and the `vein` command: same classes and order, scores within 1e-5, boxes within 1e-4 pixels | `pytest tests/python/test_gate.py` |
| C interface 1.0, 32 functions: picture or video frame in, answer out; several outputs; fine-tuning; export. Header, compiler and Python agree on every function and struct; wrong handles, sizes and buffers get an error | `pytest tests/python/test_bridge.py`, `blood test sdk/cabi` |
| A video takes no new memory after its first frames, on one thread | `blood test sdk/cabi` |
| Python: `load`, `predict`, `video`, `DataLoader`, `Trainer`, `FineTuner`, `export`, `convert`; NumPy, PyTorch and DLPack arrays are read without a copy | `pytest tests/python/test_sdk.py` |
| A detector trained from nothing through the Python package finds the objects in made-up pictures | same |
| Networks with several outputs, exported as safetensors and ONNX: within 1e-5 of PyTorch and ONNX Runtime | same |
| `vein info`, `predict`, `train`, `finetune`, `eval`, `export` and `bench`; the same seed writes the same file; a saved run goes on; mistakes get a reason, not a crash | `pytest tests/python/test_cli.py` |
| The Linux x86-64 wheel, as `vein` and as `vein-cv`, holds the library and all licence texts, and runs away from the repository without PyTorch | `pytest tests/python/test_wheel.py` |
| On GitHub's arm64 Linux (Ubuntu 24.04) and macOS 15 (Apple silicon) machines: the wheel, the Python package, the photo test above, both engines, and the Blood tests of `core`, `cv`, `models` and `sdk` | `.github/workflows/ci.yml`, job `wheel`: `test_wheel.py`, `test_sdk.py`, `test_gate.py`, `test_engines.py` |
| The camera demo in Chromium, with a made-up camera: finds and follows the objects, and asks no other server for anything | `pytest tests/python/test_demo.py` |

## Training and fine-tuning

| Works | Proof |
|---|---|
| Gradients of every layer in `docs/FORMAT.md` within 1e-5 of PyTorch, and checked by finite differences | `pytest tests/python/test_parity.py`, `blood test core/train` |
| Cross-entropy, focal, smooth L1, IoU, CIoU and Dice losses; SGD with momentum and Nesterov, Adam, AdamW; warm-up, cosine, clipping and averaged weights, all within 1e-5 of PyTorch; accumulating two half batches gives the gradient of the whole | same |
| One training step on ResNet-18, MobileNetV3, a small Vision Transformer and two test networks: gradients and batch statistics within 1e-5 of PyTorch in `f64` | `pytest tests/python/test_training.py` |
| A network trained in PyTorch, fine-tuned in Vein with LoRA, a new head and frozen layers, loads back in PyTorch with the same outputs, within 1e-5 of the largest | same |
| A run resumed from a `.vein` file writes the same bytes as an uninterrupted one | same, `blood test core/train` |
| `f16` storage while training, with loss scaling, and `f16` files | same |
| Settings such as strides and padding of any size are refused or run, and none traps | `blood test core/train` |

## Reference networks and your own blocks

"One step" means: the same starting weights, one SGD step, and the loss before and after it within 1e-4 of PyTorch in `f64`. PyTorch's own `f32` must pass the same limit in each test. The weights come from a few steps of PyTorch training, because at some weights a step magnifies rounding and even PyTorch's `f32` and `f64` differ by more. The test trains on until PyTorch's own two ways to compute in `f32` agree with its `f64`.

| Works | Proof |
|---|---|
| ResNet-18 and 50, MobileNetV2 and V3, ViT-B/16 written in Blood: one step agrees; names, shapes and initial values as torchvision, and the same description as the exporter writes for torchvision's network | `pytest tests/python/test_models.py` |
| FCOS, a detector without anchor boxes, on ResNet-18 and 50: one step agrees in all three parts of the loss; the same boxes and classes as torchvision, scores within 1e-5 | same |
| FCOS on both engines and in ONNX Runtime within 1e-4 of PyTorch, relative to the largest output | same |
| Choosing the best candidates as they come gives exactly the boxes that sorting all of them gives | same |
| Turning outputs into boxes allocates nothing once its buffers have grown | `blood test models` |
| The ConvNeXt block in `examples/custom_block`: every gradient equals a measured slope, and one step agrees with torchvision's block | `blood test examples/custom_block`, `pytest tests/python/test_models.py` |
| A repository outside this one, made with the commands in `examples/custom_block/README.md`, tests, trains and ships its own block without editing Vein; PyTorch loads the result with the same outputs, within 1e-5 | `pytest tests/python/test_custom_block.py` |

## Model files

| Works | Proof |
|---|---|
| ONNX files for every layer except custom blocks pass `onnx.checker` and agree with ONNX Runtime within 1e-4, for ResNet-18, MobileNetV3, DenseNet-121, a small Vision Transformer and three test networks; reading them back gives the same tensors | `pytest tests/python/test_files.py` |
| ONNX files from both of PyTorch's exporters run in Vein within 1e-4: ResNet-18, VGG-11, SqueezeNet, MobileNetV2 and V3, EfficientNet-B0, ConvNeXt, DenseNet-121 (EfficientNet, VGG, SqueezeNet, MobileNetV2 and ConvNeXt with the older exporter only) | same |
| GGUF files hold the same bytes for the reference reader, and files from the reference writer load | same |
| `vein.hub`: local folder first, downloads only when asked, SHA-256 checked, no pickle files | `pytest tests/python/test_hub.py` |
| Ten minutes of damaged files for each reader, without a trap: 65.0 million safetensors, 17.6 million `.vein`, 19.8 million GGUF and 14.2 million ONNX. Networks that still loaded were converted, and some also trained for one step | `blood build vein.parity.main -o build/parity`, `build/parity fuzz 101 600 FILE...` |

Vein has its own ONNX and GGUF readers although Heme has some. Heme's build Heme's own graph, which only `engine/heme` may use, and training files must also be readable without it. ONNX's checker, ONNX Runtime and the `gguf` package check ours instead.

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

## Manual and release

| Works | Proof |
|---|---|
| Every page of `docs/manual`, from cloning to the browser: each block of code runs as printed and prints what the page says. 4 are left out and marked with the reason: two start a web server that keeps running, two need a camera | `pytest tests/python/test_docs.py` |
| The reference names every Python name, C function and command | same |
| Licences, one version everywhere, size of `vein.wasm`, clean installation of the wheel, and the whole git history without secrets | `scripts/verify_release.sh` |
| The files of a release for Linux x86-64 and arm64 and macOS on Apple silicon | `scripts/package_release.sh`, in `.github/workflows/ci.yml` on each push |

Nothing is published: no package index, no GitHub release. `docs/RELEASING.md` has the owner's steps.

## Not checked here

- Windows, any GPU, and browsers other than Chromium. A real camera.
- On arm64 and macOS: the Python tests other than the four files named above.
- Speed of the filters outside the edge pipeline, and speed on arm64.
- mAP of a trained detector. FCOS agrees with torchvision after short training on made-up pictures, but it hasn't run with pretrained weights or on COCO: the download was blocked where these checks ran.
- Training a reference network from scratch to a published accuracy.

## Known limits

- **Decoding still allocates**: 3 times per PNG and 15 per JPEG, inside Blood's codecs in `image/`. Changing that means rewriting them.
- Results equal OpenCV's own code. Builds with Intel IPP round a few warped pixels differently, so the tests switch IPP off; the speed test leaves it on.
- Preprocessing equals Pillow 13. Older versions run the two resize passes in another order for some shapes.
- COCO masks stored as compressed strings are not read; outlines and plain run lengths are.
- `prefetch` can't be called directly inside a loop with Blood 0.0.28. Put one pass over the data in its own function.
- Heme stops on matrices with more than 1,000,000 columns, so Vein gives it large batches in slices.
- `raster`, `ndimage` and `skimage` from blood-numerics could not be opened from here, so the filters are Vein's own.
- ONNX Runtime runs networks 2.6 to 7 times faster on the machine measured; see `BENCHMARKS.md`.
- C and Python reach pictures, networks, videos and training. The filters and warps of `vein.cv` are for Blood programs.
- Training runs on the CPU only, and PyTorch's is 2 to 4.5 times faster; see `BENCHMARKS.md`.
- `vein finetune` and `FineTuner` give classifiers a new last layer. A detector keeps its classes.
- x86-64 builds need a processor with AVX2 (2013 or later). The Linux wheel needs glibc 2.34 or later.
- Running a network on several threads still allocates: about 550 times per picture for MobileNetV2. On one thread it doesn't.
- ONNX transformers from other programs are refused, and so is ConvNeXt from PyTorch's newer exporter. Quantised GGUF tensors are refused.
- The browser module reads safetensors and `.vein`, not GGUF or ONNX.
- A model has one input. Networks with several outputs run on the core engine only, and `predict` reads the first.
- `vein.models.fcos` takes pictures whose sides are multiples of 128.
- Custom blocks can't be exported to ONNX and run on the core engine only.
- `VEIN_E_HANDLE` doesn't distinguish a freed model from a busy one.
