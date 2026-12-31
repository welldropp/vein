# Status

Update this file whenever something starts or stops working. Every line names the command that proves it.

Checked on 31 December 2026: Linux x86-64, 2 cores of an Intel Xeon at 2.1 GHz, Blood 0.0.28, PyTorch 2.16, OpenCV 5.0.

| Works | Proof |
|---|---|
| Vein's 487 Blood tests: image codecs (471), vision, engines, model reader, custom block gradients | `blood test` (also runs Heme's own) |
| Gradients of the MNIST network within 5.4e-7 of PyTorch (limit 1e-5) | `pytest tests/python/test_gradients.py` |
| ResNet-18 and 50, MobileNetV2 and V3, VGG-11, SqueezeNet, DenseNet-121 and a small Vision Transformer, exported with `torch.fx`: both engines within 1e-4 of PyTorch, relative to the largest output | `pytest tests/python/test_export.py` |
| The exporter refuses what Vein can't reproduce | same |
| 3,000 damaged network descriptions are refused or run; none traps | same |
| F16 and BF16 files | `pytest tests/python/test_bridge.py` |
| Damaged model files are refused without a trap (300 random mutations) | same |
| `vein.h` agrees with the header the compiler generates | same |
| Grey, Gaussian blur and Sobel equal OpenCV byte for byte; NMS equals torchvision | `pytest tests/python/test_cv.py` |
| The edge pipeline allocates nothing after the first frame | `blood test cv` |
| Both engines within 1e-5 of PyTorch | `pytest tests/python/test_engines.py` |
| WebAssembly module, 366,963 bytes, same answers in Node.js 22 | `pytest tests/python/test_wasm.py` |

## Not checked here

- MNIST training after the move to `core/` (the dataset was not available). The gradients are byte-identical to before, and the audit measured 98.44%.
- **Pretrained weights.** The download sites were not reachable, so the networks above had random weights and batch statistics from random images. Accuracy on real photos is not measured.
- macOS, Windows, arm64, browsers and any GPU.
- The CI workflow: it has not run on GitHub yet.

## Known limits

- ONNX Runtime is 2 to 3 times faster; see `BENCHMARKS.md`.
- `vein.cv` isn't in the C or Python interface yet.
- Training on the tape covers same-size convolution, ReLU, 2x2 max pooling, linear layers and custom blocks. The other layers run but don't train yet.
- A model has one input and one output. A detector with several outputs must join them first.
- `VEIN_E_HANDLE` doesn't distinguish a freed model from a busy one.
