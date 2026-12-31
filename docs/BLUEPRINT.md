# Vein blueprint

Vein is a vision SDK: a photo or video frame goes in, a finished answer comes out, and C, Python and WebAssembly give the same one. The tensor engine underneath is a replaceable part.

## What comes from elsewhere

| Source | Used for | How |
|---|---|---|
| Blood `pkg/image` | Decoding, encoding, resizing | Copied, unchanged |
| [Heme](https://github.com/Cameron-Lyons/heme) v0.3.0 | Fast native inference; later training, ONNX and GPU | Pinned submodule, reached only through `engine/heme` |
| [BloodSpark](https://github.com/gl00mt1t4n/bloodspark) | The idea of reusing memory instead of allocating per step | Idea only. Its pool holds `f32` and `f64`; Vein keeps one pixel buffer per pipeline stage |
| [BloodTorch](https://github.com/ismailferdi/BloodTorch) | The discipline of testing each function against a reference | Idea only. See `tests/python/test_cv.py` |

Two engines, because one can't do both jobs. Heme is faster on native builds but makes the WebAssembly module about 1.6 MB; the core engine keeps it at 253 KB and runs custom blocks. They share one memory layout, so the same loaded weights serve both.

## How the prototype is reused

The prototype has two parts: a small neural-network proof in `app/`, and a copy of Blood's image library in `image/`. The first gets extended. The second is finished work and stays as it is.

| Prototype file | What it proves | What Vein does with it |
|---|---|---|
| `app/tape.blood` | Reverse-mode gradients with a closed `Op` enum, no stored closures | **Moved** to `core/tape.blood`; only the namespace line changed. New operations are new `Op` variants. Needed next: an inference path without the tape |
| `app/gemm.blood` | Packed 6×16 multiply with FMA, split over cores | **Moved** to `core/gemm.blood`, same change. Serves WebAssembly and custom blocks. Convolution already goes through it |
| `app/net.blood` | Convolution, pooling, dense, Adam, weight file | Stays as the MNIST example. Larger training goes through PyTorch or Heme. The private weight file gives way to safetensors |
| `app/gradcheck.blood` | Gradients agree with PyTorch | Now a test: `tests/python/test_gradients.py` |
| `app/predict.blood` | Image file to answer, and a C function with one fixed network | Its C function is generalised by `sdk/`, which loads any supported network |
| `image/decode.blood` | One entry point for nine formats, with pixel limits | Used unchanged by `vein_image_decode_rgba`. `decode_into` reuses its buffer, so the M2 data path builds on it |
| `image/resize/simd.blood` | Lane helpers for the resizer | Unchanged. Its functions are mostly private to `image`, so `cv/` calls `image.resize` and `image.resample`, not this file |
| `image/cabi/abi.blood` | The shape of a safe C function: caller-owned buffers, status codes | The pattern for `sdk/cabi`, with one correction: it uses 0 for success, and Blood also returns 0 when a call traps. Vein uses 1 |

Moving the tape and the multiply was necessary, because Blood does not let a package with `main` functions be a dependency. Gradients from before and after the move are byte-identical.

**Corrected along the way:** as delivered, `blood check` and `blood test` both refused to run, because `image/package.blood` named a test library (`verify`) that wasn't in the workspace, and the image library's 33 test files had been left out. Both are fixed: the library now comes from Blood's v0.0.28 release, and the tests are back from the audited commit (`ff0495d`) with their fixture paths adjusted.

## Repository tree

`✓` exists and is tested. `M1` to `M5` is the milestone that adds it.

```text
vein/
├── README.md  LICENSE-MIT  LICENSE-APACHE  THIRD_PARTY_LICENSES.md        ✓
├── workspace.blood  package.lock          compiler pin and members        ✓
├── core/                                  no C code, no host access
│   ├── tape.blood  gemm.blood             autograd and matrix multiply    ✓
│   ├── sequential.blood                   Layer enum, CustomBlock hook    ✓
│   ├── load.blood                         safetensors file to network     ✓
│   ├── infer.blood                        inference without the tape      M1
│   ├── graph.blood                        branches for real models         M1
│   └── *_tests.blood
├── io/
│   └── safetensors.blood                  reader                          ✓
├── image/                                 Blood's codecs and resizers     ✓
│   ├── decode.blood  resize/  resample/  png/  jpeg/  webp/  ...
│   └── LICENSE                            MIT only, copyright Anomaly
├── engine/heme/                           native engine on Heme            ✓
├── third_party/heme/                      pinned submodule, never edited   ✓
├── cv/                                    no C code, no allocation per frame
│   ├── frame.blood  filter.blood          reused buffers, grey, blur, Sobel ✓
│   ├── detect.blood                       IoU and NMS                     ✓
│   ├── preprocess, geometry, track, metric, data                          M2
├── sdk/
│   ├── include/vein.h                     versioned C99 interface         ✓
│   ├── cabi/                              logic shared by both exports    ✓
│   ├── native/                            libvein export list             ✓
│   ├── wasm/                              vein.wasm exports, vein.mjs     ✓
│   ├── python/vein/                       bridge.py; exporter in M1       ✓
│   ├── wasm/demo/                         camera detector page            M4
│   └── cli/                               the vein command                M4
├── app/                                   MNIST example and gradient dump ✓
├── jpg/                                   JPEG speed test                 ✓
├── examples/                              custom_block (M3), c/ (M4)
├── tests/python/                          PyTorch, OpenCV, C, WebAssembly ✓
├── tools/probe/                           lets tests call Blood directly   ✓
├── .github/workflows/ci.yml               every test on each push          ✓
└── docs/
    ├── BLUEPRINT.md  STATUS.md                                            ✓
    ├── BENCHMARKS.md                      measured numbers and scripts    ✓
    ├── manual/                            the user manual                 M5
    └── llms.txt  SKILL.md                 guides for coding assistants    M5
```

## How the parts connect

```text
PyTorch on GPU ── export_sequential ──► model.safetensors ◄── also loads in PyTorch
                                              │
             core/load ◄── io/safetensors ────┘
                 │
      Sequential of Layer values ── CustomBlock (yours)
                 │
        core/tape + gemm   or   engine/heme (from M1)
                 │
             sdk/cabi
            ┌────┴─────────┐
       sdk/native       sdk/wasm
      C and Python   browser and Node.js
```

## The model file

An ordinary safetensors file with two metadata entries. Tensor names and layout are PyTorch's.

```text
vein.input = "28 28 1"                                     height width channels
vein.graph = "conv2d 0.weight 0.bias;relu;maxpool2;linear 3.weight 3.bias"
```

| Step | Meaning |
|---|---|
| `conv2d W B` | Odd square kernel, stride 1, same-size zero padding. `-` for no bias |
| `relu` | |
| `maxpool2` | 2×2, stride 2 |
| `linear W B` | Flattens its input in PyTorch's channel-first order |
| `custom ID P...` | Handed to `CustomBlock` with those tensors, in file layout |

A straight list is enough until M1, which adds branches for residual networks.
