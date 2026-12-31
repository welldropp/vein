# Third-party licences

Vein's own code is `MIT OR Apache-2.0`. This file lists everything else. Update it in the same commit that adds, upgrades or removes a component, after reading the component's own licence file.

Allowed for anything linked, vendored or copied: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, Zlib, Unlicense, public domain.

## In this repository

| Component | Where | Licence | Copyright |
|---|---|---|---|
| Blood `pkg/image`, commit `ff0495d` | `image/` | MIT | 2026 Anomaly |
| image-rs 0.24.8 (VP8 loop filters, YUV coefficients and upsampling follow it) | inside `image/vp8/` | MIT or Apache-2.0, used under MIT | PistonDevelopers and image-rs contributors |
| Heme v0.3.0, commit `ae2f45c` | `third_party/heme`, submodule, unchanged | MIT | 2026 Cameron Lyons |

Vein builds only `third_party/heme/heme`, which is Blood code with no C. Its GPU engines are not built. The CUDA one needs NVIDIA's proprietary libraries, which Vein doesn't allow.

Changes made to `image/`: the test library in `package.blood` is fetched from Blood's release, and fixture paths in five test files point to `image/` instead of `pkg/image/`.

## Compiled into every build

| Component | Licence | Copyright |
|---|---|---|
| Blood 0.0.28 runtime and standard library | MIT | 2026 Anomaly |

Parts of the standard library follow other projects, including musl, FDLIBM, libdeflate, Brotli, Zstandard, Żmij and Dragonbox. **Ship Blood's `LICENSE`, `THIRD-PARTY-NOTICES.md` and `UNICODE-LICENSE.txt` with every binary.** They are in the compiler's download. FDLIBM's notice is a short permissive one that isn't on the allowed list by name; it asks only that the notice is kept.

## Used for tests only, not redistributed

| Component | Source | Licence |
|---|---|---|
| Blood `pkg/verify` 0.0.28 | fetched, pinned in `package.lock` | MIT |

Blood `pkg/blas` 0.0.28 (MIT, 2026 Anomaly) is fetched the same way, but Heme links it into builds that use the Heme engine.

## Installed by the user, not redistributed

| Component | Needed for | Licence |
|---|---|---|
| NumPy | Python package | BSD-3-Clause, with bundled parts under 0BSD, MIT, Zlib and CC0-1.0 |
| PyTorch | exporting, tests | BSD-3-Clause, with bundled parts under Apache-2.0, BSD-2-Clause, BSL-1.0, ISC, MIT and Zlib |
| safetensors | exporting, tests | Apache-2.0 |
| Pillow, pytest | tests | MIT-CMU, MIT |
| ONNX, ONNX Script, ONNX Runtime | `tools/bench_models.py` | Apache-2.0, MIT, MIT |
| OpenCV (headless), torchvision | tests | Apache-2.0 with bundled parts, BSD-3-Clause |

The default PyTorch wheel for Linux also installs NVIDIA's proprietary CUDA libraries. Vein never links or ships them.

## Planned: check each licence file again before adding

| Component | Milestone | Expected licence |
|---|---|---|
| `raster`, `ndimage` or `skimage` from blood-numerics | M2 | Per package: Apache-2.0, BSD-3-Clause and others |

## Licence texts

### MIT: Blood, Heme and image-rs

Copyright (c) 2026 Anomaly
Copyright (c) 2026 Cameron Lyons
Copyright (c) PistonDevelopers and image-rs contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### Apache-2.0

See [LICENSE-APACHE](LICENSE-APACHE).
