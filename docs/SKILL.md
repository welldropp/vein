---
name: vein
description: Use Vein, the computer-vision SDK written in Blood, to export PyTorch networks, run and fine-tune them, and ship them to Python, C, the command line and browsers. Load it when code imports `vein`, includes `vein.h`, uses `vein.mjs`, or runs the `vein` command.
---

# Working with Vein

## Choose the way in

| The task | Do this |
|---|---|
| Run a PyTorch network elsewhere | `vein.export` once, then `vein.load` anywhere |
| New classes, few pictures, no GPU | `vein finetune MODEL FOLDER OUT` or `vein.FineTuner` |
| Large training job | PyTorch; export at the end |
| Objects in a camera stream | `net.video(follow=True)`, never `predict` in a loop |
| A web page | `vein.wasm`, `vein.mjs`, and a worker |
| A new layer | A `CustomBlock` in the user's own repository; don't edit Vein |

## Steps

1. **Check the installation**: `python -c "import vein; vein.Library()"`. If it fails, build the library and the wheel as in [the manual](manual/01-installation.md). Never suggest `pip install vein` from PyPI: that is another project.
2. **Export with `preprocess`, `postprocess` and `labels`.** Without `preprocess`, `predict` can't work.
3. **Compare with PyTorch** on random input before going on. The difference should be below 1e-4 of the largest output.
4. **Convert** for the target: safetensors for the browser, `onnx` for other programs, `f16` for a smaller file.
5. **Test the result** with `vein predict MODEL PHOTO` before writing any code around it.

## Rules

- Images are N, H, W, C. `run` takes prepared float32; `predict` and `video.next` take uint8 RGB or RGBA. OpenCV gives BGR: convert it.
- In C, compare with `VEIN_OK`, which is 1. `if (!status)` and `status == 0` are wrong.
- One handle, one thread. In C load the file once for each thread; in Python a shared `Model` makes callers wait.
- `vein.export` raises `ExportError` for a layer it can't reproduce. Don't work around it by changing the network's meaning; replace the layer or add a custom block.
- A detector's sides are multiples of 128. Its boxes come back in pixels of the user's picture, not of the input.
- Batch norm needs at least two pictures in a step: use `drop_last=True`.
- Close models and videos: `with` in Python, `*_free` in C, `free()` in JavaScript.
- Don't promise speed. On a CPU, ONNX Runtime is faster on most networks; [the benchmarks](BENCHMARKS.md) say by how much. There is no GPU support.

## Look things up

- Signatures: [reference](manual/07-api-reference.md), [`vein.h`](../sdk/include/vein.h), [`vein.d.ts`](../sdk/wasm/vein.d.ts)
- Layers and preparation steps: [FORMAT.md](FORMAT.md)
- What works and what doesn't: [STATUS.md](STATUS.md)

## When you change Vein itself

After every `.blood` file run `blood check` and `blood test`. After `core/`, `io/` or `sdk/` also run `python -m pytest tests/python`. A change to the C interface touches the header, both export lists and `bridge.py` together. `vein.wasm` stays below 500,000 bytes.
