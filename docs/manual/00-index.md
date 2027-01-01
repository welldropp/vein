# The Vein manual

Vein 0.0.1 · Python 3.9 or newer · Blood 0.0.28 · Linux x86-64 and arm64, macOS on Apple silicon

Vein runs and trains vision models. One library decodes the picture, prepares it, runs the network and turns the output into classes or boxes, with the same answer from Python, C, the command line, Node.js and the browser.

Every block of code in this manual is run by [`tests/python/test_docs.py`](../../tests/python/test_docs.py), page by page, as you would type it. Blocks that can't run in a test, such as one that opens a camera, are marked in the source of the page.

## Pages

| | Page | After it you can |
|---|---|---|
| 1 | [Installation](01-installation.md) | use Vein from Python, the command line, C, WebAssembly or Blood |
| 2 | [Quick start](02-quickstart.md) | find objects in a photo, four ways |
| 3 | [From PyTorch to Vein](03-pytorch-to-vein.md) | ship a network you trained in PyTorch |
| 4 | [Data loaders and video](04-dataloaders-video.md) | feed pictures to training and frames to a model |
| 5 | [Training and fine-tuning](05-training-finetuning.md) | teach a network your classes, stop and go on, add your own layer |
| 6 | [WebAssembly](06-webassembly-edge.md) | run a model in a browser or in Node.js |
| 7 | [Reference](07-api-reference.md) | look up any function or command |

Follow page 1 first. The other pages start where it ends and don't need each other.

## How the parts fit together

```text
   PyTorch ── vein.export ──┐            ┌── Python   vein
                            ▼            ├── C        vein.h, libvein
   vein.Trainer ──►  model file  ──►     ├── shell    vein
                   (safetensors)         ├── browser  vein.mjs, vein.wasm
                                         └── Blood    vein, vein.cv, vein.models

   photo ──► decode ──► prepare ──► network ──► read the answer ──► classes, boxes, tracks
              image/      vein.pre    vein.graph   vein.post, vein.labels
```

The model file holds more than the weights. It says how a picture must be prepared, what the layers are and how to read the output, so a program needs only the file. It is an ordinary safetensors file and still loads in PyTorch. [FORMAT.md](../FORMAT.md) describes it.

## Which way in

| You want to | Use |
|---|---|
| Train a large network on a GPU | PyTorch, then [page 3](03-pytorch-to-vein.md) |
| Teach a trained network new classes on a CPU | `vein finetune` or `vein.FineTuner`, [page 5](05-training-finetuning.md) |
| Put a model into a C or C++ program | [page 2](02-quickstart.md#4-from-c) |
| Keep pictures on the user's device | [page 6](06-webassembly-edge.md) |
| The shortest time for one picture on an Intel CPU | ONNX Runtime; see [BENCHMARKS.md](../BENCHMARKS.md) |

There is no GPU support yet. [STATUS.md](../STATUS.md) lists what works, what doesn't, and the command that proves each line.

- [LOFOP integration](09-lofop-integration.md)
