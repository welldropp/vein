# Status

Update this file whenever something starts or stops working. Every line names the command that proves it.

Checked on 31 December 2026: Linux x86-64, 2 cores of an Intel Xeon at 2.1 GHz, Blood 0.0.28, PyTorch 2.16, OpenCV 5.0.

| Works | Proof |
|---|---|
| Vein's 482 Blood tests: image codecs (471), vision, engines, model reader, custom block gradients | `blood test` (also runs Heme's own) |
| Gradients of the MNIST network within 5.4e-7 of PyTorch (limit 1e-5) | `pytest tests/python/test_gradients.py` |
| Exported PyTorch networks within 1e-5 of PyTorch, including F16 and BF16 files | `pytest tests/python/test_bridge.py` |
| Damaged model files are refused without a trap (300 random mutations) | same |
| `vein.h` agrees with the header the compiler generates | same |
| Grey, Gaussian blur and Sobel equal OpenCV byte for byte; NMS equals torchvision | `pytest tests/python/test_cv.py` |
| The edge pipeline allocates nothing after the first frame | `blood test cv` |
| Both engines within 1e-5 of PyTorch | `pytest tests/python/test_engines.py` |
| WebAssembly module, 252,831 bytes, same answers in Node.js 22 | `pytest tests/python/test_wasm.py` |

## Not checked here

- MNIST training after the move to `core/` (the dataset was not available). The gradients are byte-identical to before, and the audit measured 98.44%.
- macOS, Windows, arm64, browsers and any GPU.
- The CI workflow: it has not run on GitHub yet.

## Known limits

- `libvein` doesn't use the Heme engine yet, and `vein.cv` isn't in the C interface yet.
- `Sequential.predict` runs on the full training tape and copies all weights on every call. M1 fixes both.
- `VEIN_E_HANDLE` doesn't distinguish a freed model from a busy one.
- `export_sequential` handles plain `nn.Sequential` models with Conv2d, ReLU, MaxPool2d, Flatten, Linear and Dropout.
