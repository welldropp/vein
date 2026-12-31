# Vein blueprint

Vein is a vision SDK: a photo or video frame goes in, a finished answer comes out, and C, Python and WebAssembly give the same one. The tensor engine underneath is a replaceable part.

## What comes from elsewhere

| Source | Used for | How |
|---|---|---|
| Blood `pkg/image` | Decoding, encoding, resizing | Copied, unchanged |
| [Heme](https://github.com/Cameron-Lyons/heme) v0.3.0 | A second native engine; later GPU | Pinned submodule, reached only through `engine/heme` |
| [BloodSpark](https://github.com/gl00mt1t4n/bloodspark) | The idea of reusing memory instead of allocating per step | Idea only. Its pool holds `f32` and `f64`; Vein keeps one pixel buffer per pipeline stage |
| [BloodTorch](https://github.com/ismailferdi/BloodTorch) | The discipline of testing each function against a reference | Idea only. See `tests/python/test_cv.py` |

Two engines run the same model. The core engine is the default everywhere: it is much faster for MobileNets and on one thread, keeps the WebAssembly module below 500 KB and runs custom blocks. Heme can be selected in `libvein`: it is faster for ResNet-50 and Vision Transformers on several threads, it checks our answers, and it leads to GPUs later ([GPU_HANDOVER.md](GPU_HANDOVER.md)). They share one memory layout, so the same loaded weights serve both.

## How the prototype is reused

The prototype has two parts: a small neural-network proof in `app/`, and a copy of Blood's image library in `image/`. The first gets extended. The second is finished work and stays as it is.

| Prototype file | What it proves | What Vein does with it |
|---|---|---|
| `app/tape.blood` | Reverse-mode gradients with a closed `Op` enum, no stored closures | **Moved** to `core/train/tape.blood`; only the namespace line changed. New operations are new `Op` variants |
| `app/gemm.blood` | Packed 6×16 multiply with FMA, split over cores | **Moved** to `core/gemm.blood`, same change. Serves WebAssembly and custom blocks. Convolution already goes through it |
| `app/net.blood` | Convolution, pooling, dense, Adam, weight file | Stays as the MNIST example. Larger training goes through PyTorch. The private weight file gives way to safetensors |
| `app/gradcheck.blood` | Gradients agree with PyTorch | Now a test: `tests/python/test_gradients.py` |
| `app/predict.blood` | Image file to answer, and a C function with one fixed network | Its C function is generalised by `sdk/`, which loads any supported network |
| `image/decode.blood` | One entry point for nine formats, with pixel limits | Used unchanged by `vein_image_decode_rgba`. `decode_into` reuses its buffer, so the M2 data path builds on it |
| `image/resize/simd.blood` | Lane helpers for the resizer | Unchanged. Its functions are mostly private to `image`, so `cv/` calls `image.resize` and `image.resample`, not this file |
| `image/cabi/abi.blood` | The shape of a safe C function: caller-owned buffers, status codes | The pattern for `sdk/cabi`, with one correction: it uses 0 for success, and Blood also returns 0 when a call traps. Vein uses 1 |

Moving the tape and the multiply was necessary, because Blood does not let a package with `main` functions be a dependency. Gradients from before and after the move are byte-identical.

**Corrected along the way:** as delivered, `blood check` and `blood test` both refused to run, because `image/package.blood` named a test library (`verify`) that wasn't in the workspace, and the image library's 33 test files had been left out. Both are fixed: the library now comes from Blood's v0.0.28 release, and the tests are back from the audited commit (`ff0495d`) with their fixture paths adjusted.

## Repository tree

`✓` exists and is tested.

```text
vein/
├── README.md  LICENSE  THIRD_PARTY_LICENSES.md                    ✓
├── workspace.blood  package.lock          compiler pin and members        ✓
├── core/                                  no C code, no host access
│   ├── gemm.blood                        matrix multiply                 ✓
│   ├── model.blood                        Layer enum, graph, CustomBlock  ✓
│   ├── load.blood                         safetensors file to network     ✓
│   ├── infer.blood  vmath.blood           inference without the tape      ✓
│   ├── train/                             tape, losses, optimisers, LoRA  ✓
│   ├── onnx_in.blood  onnx_out.blood      ONNX to and from a network      ✓
│   └── *_tests.blood
├── io/
│   ├── safetensors  writer  sealed        safetensors and .vein           ✓
│   └── proto  onnx  gguf                  other containers                ✓
├── image/                                 Blood's codecs and resizers     ✓
│   ├── decode.blood  resize/  resample/  png/  jpeg/  webp/  ...
│   └── LICENSE                            MIT only, copyright Anomaly
├── engine/heme/                           native engine on Heme            ✓
├── third_party/heme/                      pinned submodule, never edited   ✓
├── cv/                                    no C code, no allocation per frame
│   ├── frame  filter  point  morph  canny  label  resize  warp            ✓
│   ├── preprocess.blood                   picture to network input        ✓
│   ├── detect  score  track               boxes, mAP, SORT                ✓
│   └── data/                              label files, augmentation, loader ✓
├── sdk/
│   ├── include/vein.h                     versioned C99 interface         ✓
│   ├── cabi/                              logic shared by both exports    ✓
│   ├── native/                            libvein export list             ✓
│   ├── photo/                             picture file to input           ✓
│   ├── wasm/                              vein.wasm exports, vein.mjs     ✓
│   ├── wasm/demo/                         camera detector page            ✓
│   ├── python/                            package, training, wheels       ✓
│   └── cli/                               the vein command                ✓
├── app/                                   MNIST example and gradient dump ✓
├── jpg/                                   JPEG speed test                 ✓
├── models/                                reference networks, trainer    ✓
├── examples/                              custom_block, c/, sample data   ✓
├── tests/python/                          PyTorch, OpenCV, C, WebAssembly ✓
├── tools/probe/  tools/parity/            let tests call Blood directly    ✓
├── scripts/                               release checks and packaging    ✓
├── .github/workflows/                     every test on each push; release files ✓
└── docs/
    ├── BLUEPRINT.md  STATUS.md                                            ✓
    ├── BENCHMARKS.md                      measured numbers and scripts    ✓
    ├── manual/                            the user manual, run as a test  ✓
    ├── llms.txt  SKILL.md                 guides for coding assistants    ✓
    └── RELEASING.md  GPU_HANDOVER.md      what the owner does next        ✓
```

## How the parts connect

```text
PyTorch on GPU ── vein.export ────────► model.safetensors ◄── also loads in PyTorch
                                              │
             core/load ◄── io/safetensors ────┘
                 │
      Model: a graph of layers ── CustomBlock (yours)
                 │
       core/infer + gemm   or   engine/heme
                 │
             sdk/cabi
            ┌────┴─────────┐
       sdk/native       sdk/wasm            sdk/cli uses the packages
      C and Python   browser and Node.js    above it directly
```

## The model file

An ordinary safetensors file whose metadata describes the network. See [FORMAT.md](FORMAT.md).
