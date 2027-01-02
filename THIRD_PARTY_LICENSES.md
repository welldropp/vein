# Third-party licences

Vein's own code is [MIT](LICENSE). This file lists everything else. Update it in the same commit that adds, upgrades or removes a component, after reading the component's own licence file.

Allowed for anything linked, vendored or copied: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, Zlib, Unlicense, public domain.

## In this repository

| Component | Where | Licence | Copyright |
|---|---|---|---|
| Blood `pkg/image`, commit `ff0495d` | `image/` | MIT | 2026 Anomaly |
| image-rs 0.24.8 (VP8 loop filters, YUV coefficients and upsampling follow it) | inside `image/vp8/` | MIT or Apache-2.0, used under MIT | PistonDevelopers and image-rs contributors |
| pycocotools 2.0.11 (`cv/data/mask.blood` follows the method of its `maskApi.c`) | `cv/data/mask.blood` | BSD-2-Clause | 2014 Piotr Dollar and Tsung-Yi Lin |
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
| [LOFOP](https://github.com/tedo001/LOFOP) | optional interoperability, installed separately by the user | Apache-2.0 |
| Pillow, pytest | optional label-mask reader (Pillow) and tests | MIT-CMU, MIT |
| ONNX, ONNX Script, ONNX Runtime | tests, `tools/bench_*.py` | Apache-2.0, MIT, MIT |
| gguf | tests | MIT |
| OpenCV (headless), torchvision | tests | Apache-2.0 with bundled parts, BSD-3-Clause |
| pycocotools | tests | BSD-2-Clause |
| setuptools, wheel | building the Python wheel | MIT |
| Playwright and the Chromium it downloads | the test of the browser demo | Apache-2.0; BSD-3-Clause with bundled parts |

The default PyTorch wheel for Linux also installs NVIDIA's proprietary CUDA libraries. Vein never links or ships them.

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

### BSD-2-Clause: pycocotools

Copyright (c) 2014, Piotr Dollar and Tsung-Yi Lin
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

The views and conclusions contained in the software and documentation are those
of the authors and should not be interpreted as representing official policies,
either expressed or implied, of the FreeBSD Project.
