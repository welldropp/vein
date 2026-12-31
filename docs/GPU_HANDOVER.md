# Moving to a GPU

The checklist for M7: running Vein's networks on NVIDIA, Apple and Vulkan GPUs through [Heme](https://github.com/Cameron-Lyons/heme). It is written for whoever opens this repository on a machine with a GPU.

**Nothing here has run on a GPU yet.** The machine Vein was made on has none. What was checked there is marked ✓; everything else is what Heme's source at the pinned commit `ae2f45c` says, and has to be proved.

## What exists

- ✓ `engine/heme/engine.blood` turns a `vein.Model` into a `heme.Graph` and runs it on the processor. Its answers equal Vein's own engine and PyTorch (`tests/python/test_engines.py`).
- Heme's package `heme.cuda` runs the same kind of graph on a GPU. Despite its name it serves every GPU: it opens a shared library, `libheme_cuda.so`, `libheme_metal.dylib` or `libheme_vulkan.so`, that has one C interface.
- So the work is to hand the graph that `Engine.new` builds to `heme.cuda.Session`, and to prove that the answers stay the same.

## Decisions for the owner first

- [ ] **CUDA's licence.** `libheme_cuda.so` links NVIDIA's cuBLAS, which isn't open source. Vein's rules allow only MIT, Apache, BSD, Zlib, Unlicense and public-domain parts, so either that rule gets an exception or the CUDA library is something users build themselves. Vulkan and Metal don't raise the question.
- [ ] **Native code.** Vein's library is pure Blood today, and the README says so. `heme.cuda` compiles a small C bridge and loads native code with all rights of the process. Keep it in a package of its own, so that the ordinary library stays as it is.
- [ ] **Heme's version.** Stay at `ae2f45c` until the checks below pass. Moving it is a separate decision.

## 1. Prepare the machine

- [ ] Follow [the installation](manual/01-installation.md), then run `scripts/verify_release.sh` and `python -m pytest tests/python`. Everything must pass before any GPU work, so that later failures are new ones.
- [ ] Work on a copy of Heme. The submodule in `third_party/heme` is never edited, not even by a build:

  ```sh
  cp -r third_party/heme ../heme-gpu
  ```

- [ ] Write down the GPU, driver and toolkit versions. Every number and result in the documents names them.

| | Needs | Look |
|---|---|---|
| NVIDIA | driver, CUDA toolkit with `nvcc` and cuBLAS | `nvidia-smi`, `nvcc --version` |
| Apple | Xcode's command-line tools | `xcrun --find metal` |
| Vulkan | driver, loader and headers, `glslc` from shaderc | `vulkaninfo --summary`, `glslc --version` |

## 2. Prove Heme alone

In the copy, in this order. Don't touch Vein until the line for your GPU passes.

- [ ] `make test-cpu`: the same interface without a GPU. If this fails, the problem is the machine, not the GPU. ✓ It passed on the machine without a GPU, in 20 seconds.
- [ ] NVIDIA: `make test-cuda CUDA_ARCH=native`. Without a toolkit, `make cuda-toolkit` downloads one into a cache. `make check-cuda` compiles for all generations.
- [ ] Apple: `make test-metal`
- [ ] Vulkan: `make test-vulkan`

Each builds the library in `build/` and compares it with Heme's own answers (`demo.parity.main`). Save the output. If one fails, stop and tell the owner; nobody opens an issue at Heme without being asked to.

## 3. Connect it

- [ ] Split `Engine.new` in `engine/heme/engine.blood`: one function builds the graph and returns `g`, `x`, `out`, `shape` and `slices`; the engine for the processor keeps using it. No test may change.
- [ ] Add a package `engine/gpu`, namespace `vein.gpu`. Its `package.blood` depends on `vein`, `vein.heme`, `heme` and `Dep { name: "heme.cuda", allow_ffi: true }`. Add it and `third_party/heme/cuda` to `workspace.blood`.
- [ ] Its engine opens a session once and keeps it. Weights are constants in the graph, so they are uploaded once:

  ```text
  let session = heme.cuda.Session.open(g, library, device)?     // needs { heme.cuda.Native }
  session.assign(x, images)?                                    // every batch
  session.forward_to(out)?
  let answer = session.read(out)?
  heme.cuda.Session.close(move session)                         // when the model is freed
  ```

- [ ] Programs that use it say `provide { heme.cuda.Native }` in `main` or at the exported function. Nothing that `sdk/wasm` uses may depend on the package.
- [ ] Keep the options at their defaults first: `PedanticF32` arithmetic, `F32` storage, no buffer pool. Faster ones come after everything is equal.
- [ ] A path to a GPU library runs native code. Take it only from the caller or from an environment variable, never from a model file.
- [ ] `Engine.new` returns `None` for custom blocks and networks with several outputs, and FCOS has fifteen. Detectors need several outputs read from one graph; until then they stay on the processor.

## 4. Prove that the answers are equal

Test first, with the same limits as everywhere: relative error up to 1e-5 against PyTorch in 32-bit arithmetic. **Don't loosen a limit.** If a network misses it, find the layer: compare the outputs after each one, and compare against `Engine` on the processor, which uses the same graph.

- [ ] Every layer alone, with the cases of `tests/python/test_engines.py`, run once more with the GPU engine
- [ ] ResNet-18 and -50, MobileNetV2 and V3, ViT-B/16, at batches 1 and 8
- [ ] The slices of a batch: `slice_of` works around a limit of Heme on the processor. See if the GPU has it too
- [ ] The same model 1,000 times: memory on the GPU stays level (`nvidia-smi`), and every answer is the same
- [ ] A missing library, a wrong device number and a full GPU return an error and don't end the process
- [ ] Two models at once, and opening and freeing 100 models

## 5. Give it to users

- [ ] C: a new value for the `engine` of `vein_model_load_engine` in `vein.h`. That is an addition, so the minor version rises; change the header, both export lists and `bridge.py` in one commit
- [ ] Python: `vein.load(path, engine="cuda")`, and the same for `"metal"` and `"vulkan"`. `"auto"` stays on the processor until measurements say otherwise
- [ ] The wheel stays without GPU libraries. If the owner wants GPU wheels, they are separate packages

## 6. Measure

- [ ] `tools/bench_models.py` and `tools/bench_pipeline.py` with the GPU engine, against PyTorch on the same GPU. Include copying the pictures there and back, and leave out the first runs, which build and record
- [ ] Put the tables into [BENCHMARKS.md](BENCHMARKS.md) with GPU, driver and command, also where Vein loses
- [ ] Only then `Tf32`, `Fp16` and the buffer pool, each with its speed and its error side by side

## 7. Training

After inference is done, and as a milestone of its own. Vein's tape and optimisers run on the processor; Heme trains its own graphs (`Session.train_step`). Decide then whether to translate the tape or to send single operations to the GPU.

## Done means

Section 4 passes on real hardware for at least one GPU, [STATUS.md](STATUS.md) names that GPU with the proving command, and CI still passes on machines without one. GitHub's ordinary runners have no GPU, so say in STATUS.md that these tests run by hand.
