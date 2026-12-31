# Hema blueprint

## How the prototype is reused

The prototype has two parts: a small neural-network proof in `app/`, and a copy of Blood's image library in `image/`. The first gets extended. The second is finished work and stays as it is.

| Prototype file | What it proves | What Hema does with it |
|---|---|---|
| `app/tape.blood` | Reverse-mode gradients with a closed `Op` enum, no stored closures | **Moved** to `core/tape.blood`; only the namespace line changed. New operations are new `Op` variants. Needed next: N-dimensional shapes and an inference mode |
| `app/gemm.blood` | Packed 6×16 multiply with FMA, split over cores | **Moved** to `core/gemm.blood`, same change. Becomes the default backend. Convolution already goes through it |
| `app/net.blood` | Convolution, pooling, dense, Adam, weight file | Stays as the MNIST example. Adam moves to `core/optim.blood` in M1. The private weight file gives way to safetensors |
| `app/gradcheck.blood` | Gradients agree with PyTorch | Now a test: `tests/python/test_gradients.py` |
| `app/predict.blood` | Image file to answer, and a C function with one fixed network | Its C function is generalised by `sdk/`, which loads any supported network |
| `image/decode.blood` | One entry point for nine formats, with pixel limits | Used unchanged by `hema_image_decode_rgba`. `decode_into` reuses its buffer, so the M4 data loader builds on it |
| `image/resize/simd.blood` | Lane helpers for the resizer | Unchanged. Its functions are mostly private to `image`, so `cv/` calls `image.resize` and `image.resample`, not this file |
| `image/cabi/abi.blood` | The shape of a safe C function: caller-owned buffers, status codes | The pattern for `sdk/cabi`, with one correction: it uses 0 for success, and Blood also returns 0 when a call traps. Hema uses 1 |

Moving the tape and the multiply was necessary, because Blood does not let a package with `main` functions be a dependency. Gradients from before and after the move are byte-identical.

**Corrected along the way:** as delivered, `blood check` and `blood test` both refused to run, because `image/package.blood` named a test library (`verify`) that wasn't in the workspace, and the image library's 33 test files had been left out. Both are fixed: the library now comes from Blood's v0.0.28 release, and the tests are back from the audited commit (`ff0495d`) with their fixture paths adjusted.

## Repository tree

`✓` exists and is tested. `M1` to `M5` is the milestone that adds it.

```text
hema/
├── README.md  LICENSE-MIT  LICENSE-APACHE  THIRD_PARTY_LICENSES.md        ✓
├── workspace.blood  package.lock          compiler pin and members        ✓
├── core/                                  no C code, no host access
│   ├── tape.blood  gemm.blood             autograd and matrix multiply    ✓
│   ├── sequential.blood                   Layer enum, CustomBlock hook    ✓
│   ├── load.blood                         safetensors file to network     ✓
│   ├── tensor.blood                       N-dimensional tensors, views    M1
│   ├── ops/                               conv, pool, norm, attention     M1
│   ├── loss.blood  optim.blood  schedule.blood  checkpoint.blood          M1
│   └── *_tests.blood
├── io/
│   ├── safetensors.blood                  reader                          ✓
│   ├── safetensors_write.blood  gguf.blood                                M3
├── image/                                 Blood's codecs and resizers     ✓
│   ├── decode.blood  resize/  resample/  png/  jpeg/  webp/  ...
│   └── LICENSE                            MIT only, copyright Anomaly
├── backend/
│   ├── backend.blood                      service every backend provides   M2
│   ├── cpu/                               pure Blood, AVX2 and NEON       M2
│   ├── openblas/                          through Blood's blas.cblas      M2
│   ├── wgpu/                              Vulkan and Metal compute        M2
│   └── quant/                             8-bit kernels                   M2
├── cv/
│   ├── filter/  edge/  morph/  warp/  feature/  flow/  track/             M4
│   ├── data/                              COCO, YOLO, VOC, augmentation   M4
│   ├── metric/                            IoU, NMS, mAP                   M4
│   └── model/                             ResNet, U-Net, detector, ViT    M4
├── sdk/
│   ├── include/hema.h                     versioned C99 interface         ✓
│   ├── cabi/                              logic shared by both exports    ✓
│   ├── native/                            libhema export list             ✓
│   ├── wasm/                              hema.wasm exports, hema.mjs     ✓
│   ├── python/hema/                       bridge.py; exporter in M3       ✓
│   └── cli/                               the hema command                M5
├── app/                                   MNIST example and gradient dump ✓
├── jpg/                                   JPEG speed test                 ✓
├── examples/                              custom_block (M1), c/ and web/ (M5)
├── tests/python/                          PyTorch, C and WebAssembly      ✓
└── docs/
    ├── BLUEPRINT.md  STATUS.md                                            ✓
    ├── BENCHMARKS.md                                                      M2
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
        core/tape ──► gemm (backend service from M2)
                 │
             sdk/cabi
            ┌────┴─────────┐
       sdk/native       sdk/wasm
      C and Python   browser and Node.js
```

## The model file

An ordinary safetensors file with two metadata entries. Tensor names and layout are PyTorch's.

```text
hema.input = "28 28 1"                                     height width channels
hema.graph = "conv2d 0.weight 0.bias;relu;maxpool2;linear 3.weight 3.bias"
```

| Step | Meaning |
|---|---|
| `conv2d W B` | Odd square kernel, stride 1, same-size zero padding. `-` for no bias |
| `relu` | |
| `maxpool2` | 2×2, stride 2 |
| `linear W B` | Flattens its input in PyTorch's channel-first order |
| `custom ID P...` | Handed to `CustomBlock` with those tensors, in file layout |

A straight list is enough until M3, which adds branches for residual networks.
