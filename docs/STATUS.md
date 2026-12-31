# Status

Update this file whenever something starts or stops working. Every line names the command that proves it.

Checked on 31 December 2026: Linux x86-64, 2 cores of an Intel Xeon at 2.1 GHz, Blood 0.0.28, PyTorch 2.16.

| Works | Proof |
|---|---|
| 476 Blood tests: image codecs (471), safetensors reader, custom block gradients | `blood test` |
| Gradients of the MNIST network within 5.4e-7 of PyTorch (limit 1e-5) | `pytest tests/python/test_gradients.py` |
| Exported PyTorch networks within 1e-5 of PyTorch, including F16 and BF16 files | `pytest tests/python/test_bridge.py` |
| Damaged model files are refused without a trap (300 random mutations) | same |
| `hema.h` agrees with the header the compiler generates | same |
| WebAssembly module, 252,831 bytes, same answers in Node.js 22 | `pytest tests/python/test_wasm.py` |

## Not checked here

- MNIST training after the move to `core/` (the dataset was not available). The gradients are byte-identical to before, and the audit measured 98.44%.
- macOS, Windows, arm64, browsers and any GPU.

## Known limits

- `Sequential.predict` runs on the full training tape and copies all weights on every call. Inference mode in M1 fixes both.
- `HEMA_E_HANDLE` doesn't distinguish a freed model from a busy one.
- `export_sequential` handles plain `nn.Sequential` models with Conv2d, ReLU, MaxPool2d, Flatten, Linear and Dropout.
