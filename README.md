# Hema

A computer-vision SDK written in [Blood](https://github.com/anomalyco/blood). Train in PyTorch, then ship image decoding, vision filters and the network as one library for C, Python, Node.js and the browser.

> **Early stage.** Small convolutional networks run end to end today. See [what works](docs/STATUS.md) and [what is planned](docs/BLUEPRINT.md). Blood itself is pre-alpha, so the compiler version is pinned to 0.0.28.

- **One model file.** Hema reads a safetensors file that keeps PyTorch's names and layout, so the same file still loads in PyTorch.
- **Checked against PyTorch.** Outputs and gradients are tested to 1e-5.
- **Checked against OpenCV.** Grey conversion, blur and Sobel edges give the same bytes.
- **Made for video.** The edge pipeline makes no heap allocation after its first frame.
- **No C dependencies.** Codecs, filters, engines and model reader are all Blood.
- **Small on the web.** The WebAssembly module is 253 KB.

See [measured speed, including where Hema is slower](docs/BENCHMARKS.md).

## Quick start

You need [Blood 0.0.28](https://github.com/anomalyco/blood#get-started), Clang 16 or newer, and Python 3.9 or newer.

```sh
git submodule update --init
mkdir -p build
blood build hema.native --emit cdylib -o build/libhema.so    # libhema.dylib on macOS
pip install -e "sdk/python[export]"
python -m hema        # exports a network and compares Hema with PyTorch
```

### Export from PyTorch and run

```python
import torch
from torch import nn
from hema import Library, export_sequential

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(8 * 14 * 14, 10),
)
# ... train it on a GPU as usual ...
export_sequential(model, (1, 28, 28), "digits.safetensors")

images = torch.rand(4, 1, 28, 28)
with Library().load("digits.safetensors") as net:
    scores = net.run(images.permute(0, 2, 3, 1).numpy())    # Hema takes NHWC
```

The exporter raises `ExportError` for a layer Hema can't run yet, rather than write a file that gives different answers.

### From C

```c
#include "hema.h"

int classify(const uint8_t *file, size_t file_len, const float *image, float scores[10]) {
    hema_model model;
    if (hema_model_load(file, file_len, &model) != HEMA_OK) return -1;
    int32_t status = hema_model_run(model, image, 28 * 28, 1, scores, 10);
    hema_model_free(model);
    return status == HEMA_OK ? 0 : -1;
}
```

Success is `HEMA_OK`, which is 1, not 0. [`hema.h`](sdk/include/hema.h) explains why.

### In the browser or Node.js

```sh
blood build hema.wasm --target wasm32-unknown-unknown --emit cdylib -o build/hema.wasm    # needs wasm-ld
```

```js
import { instantiate } from "./sdk/wasm/hema.mjs";

const hema = await instantiate(wasmBytes);
const net = hema.load(modelBytes);
const scores = net.run(pixels);    // Float32Array, NHWC
net.free();
```

### In Blood

```blood
/// Returns one row of scores per image. `pixels` is NHWC.
pub fn score(file: [u8], n: u64, move pixels: Vec<f32>) -> Vec<f32> needs { std.tasks.Tasks } fails { hema.Error } {
    provide { hema.NoCustom } {
        let net = hema.Sequential.load(file)?
        net.predict(n, move pixels)
    }
}
```

### Edges on video

```blood
/// Edge strength for each RGB frame. Only the first call allocates.
pub fn next(mut edges: hema.cv.Edges, rgb: [u8], w: u64, h: u64) -> [u8] from { edges } fails { hema.cv.Error } {
    edges.run(rgb, w, h, 3)?
    edges.out.data.view_of()
}
```

To use your own architecture, write a `layer` for `hema.CustomBlock`. A block built from tape operations gets its gradients for free; see [`core/sequential_tests.blood`](core/sequential_tests.blood).

## PyTorch and Hema together

| Job | Use |
|---|---|
| Training large models on GPUs | PyTorch |
| Moving weights | safetensors |
| Decoding images, inference, small-scale training on a CPU | Hema |
| Shipping to C, Python, Node.js and browsers | Hema |

There is no GPU support yet.

## Development

```sh
blood check && blood test
pip install torch torchvision numpy safetensors pillow opencv-python-headless pytest
python -m pytest tests/python
```

## Licence

Hema is licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. Unless you say otherwise, any contribution you submit is licensed the same way.

The `image/` directory comes from the Blood project and `third_party/heme` from Heme; both are MIT only. [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) lists everything else.
