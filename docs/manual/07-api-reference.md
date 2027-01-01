# 7. Reference

[Python](#python) · [Command line](#command-line) · [C](#c) · [JavaScript](#javascript) · [Blood](#blood)

A test compares this page with the code: every public name of the Python package, every function in `vein.h` and every command must be here.

## Python

Pictures and network inputs are always height, width, channels. A path may be a string or a `Path`; bytes of a file work wherever a path does.

### Models

| Name | What it does |
|---|---|
| `load(source, engine="auto")` | Loads a safetensors, `.vein`, ONNX or GGUF file and returns a `Model`. `engine` is `"core"`, `"heme"` or `"auto"`, which means core |
| `Library(path=None)` | The loaded library itself. Everything opens one when needed; make your own to use another file |
| `hub.load(name, url=, sha256=, download=False, root=)` | Loads a file from `~/.cache/vein`. It downloads only if you ask, and checks the SHA-256 |

**`Model`** — use it with `with`, or call `close()`. Several threads may share one; they take turns.

| Member | Meaning |
|---|---|
| `predict(image, min_score=None, limit=300)` | A `Result` for a picture: a path, bytes of a file, or uint8 pixels (H, W, 3 or 4) |
| `video(follow=False, limit=300)` | A `Video` |
| `run(images, out=None)` | The first output for prepared images (N, H, W, C), one flat row for each |
| `run_all(images)` | Every output, each (N, H, W, C) |
| `prepare(image)` | Decodes and prepares one file for `run` |
| `input_shape`, `output_shape`, `output_shapes` | Sizes |
| `engine`, `labels`, `preprocess`, `postprocess` | What the file says, and which engine runs it |

**`Video`** — `next(frame, min_score=None)` gives a `Result` for uint8 pixels.

**`Result`** — a list of `Item` values, best first. The arrays `boxes`, `scores`, `class_ids` and `tracks` hold the same.

**`Item`** — `box` (left, top, right, bottom in pixels of your picture), `score`, `class_id`, `label`, `track`.

A `Library` also has `image_size(data)`, which returns width and height, and `decode_image(data, size=None)`, which returns RGBA pixels.

### Data

| Name | What it does |
|---|---|
| `ImageFolder(root)` | One folder for each class. `classes` holds their names |
| `CocoObjects(annotations, images)` | Boxes from a COCO file. `classes` holds the names |
| `DataLoader(samples, size, steps, batch_size=16, shuffle=True, drop_last=False, vary=(), channels=3, seed=0, workers=None, ahead=2)` | Batches for training; see [page 4](04-dataloaders-video.md) |

### Training

| Name | What it does |
|---|---|
| `reference(name, classes, size=(224, 224), seed=0)` | A model file with fresh weights, as bytes. Names: `resnet18`, `resnet50`, `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large`, `vit_b_16`, `fcos_resnet18`, `fcos_resnet50` |
| `Trainer(source, rule="adamw", decay=0.01, momentum=0.9, average=0, clip=0, smoothing=0)` | Trains any model file, or goes on with a saved run |
| `FineTuner(source, classes, lora=0, seed=0, ...)` | A `Trainer` with everything frozen but a new last layer |
| `accuracy(model, loader)` | The share of right answers |

| Member of `Trainer` | Meaning |
|---|---|
| `step(images, targets, rate)` | One step; returns the loss before it |
| `fit(loader, epochs=1, rate=1e-3, warm=None, on_step=None)` | Whole passes; returns the mean loss of each |
| `freeze(prefix="")`, `unfreeze(prefix="")` | Choose what is trained; return how many tensors changed |
| `new_head(classes, seed=0)` | A fresh last layer |
| `add_lora(prefix="", rank=8, alpha=8, seed=0)` | Small trained matrices beside frozen layers |
| `note(preprocess=, postprocess=, labels=)` | What the saved file says about pictures and answers |
| `model()` | The network as it is now, as a `Model` |
| `save(path, kind=None)`, `to_bytes(kind="f32")` | `f32`, `f16`, `onnx`, `gguf`, `vein`, or `run` to go on later |
| `steps`, `input_shape`, `output_shape` | |

### Files

| Name | What it does |
|---|---|
| `export(model, shape, path, kind=None, preprocess=, postprocess=, labels=, dtype=)` | A PyTorch network as any kind of file. `shape` is channels, height, width |
| `export_model(...)` | The same, always safetensors |
| `convert(source, path, kind=None)` | One kind of model file into another |

### Errors

`VeinError` has the C interface's `status`. `ExportError` names a layer that Vein can't reproduce, and `hub.HubError` a file that is missing or has the wrong SHA-256. Wrong Python values are `ValueError`.

`VEIN_LIB` names another libvein. `BLOOD_THREADS` sets the number of threads; set it before Python starts.

## Command line

| Command | What it does |
|---|---|
| `vein info MODEL` | Sizes, layers, parameters, classes and preparation |
| `vein predict MODEL PHOTO...` | Classes or objects. `--min-score`, `--limit`, `--json` for one line of JSON each |
| `vein train DATA OUT` | A new network. `--net`, `--size` |
| `vein finetune MODEL DATA OUT` | New classes for a trained one. `--all`, `--lora RANK` |
| `vein eval MODEL DATA` | Top-1 and top-5, or COCO average precision. `--images`, `--min-score` |
| `vein export MODEL OUT` | Another kind of file. `--kind f32\|f16\|onnx\|gguf\|vein`; by default the ending decides |
| `vein bench MODEL` | Times it on this computer. `--seconds`, `--batch` |

`DATA` is a folder with a folder for each class, or a COCO file together with `--images FOLDER`.

`train` and `finetune` share `--epochs`, `--batch`, `--rate`, `--vary flip,crop,colour`, `--average`, `--clip`, `--sgd`, `--seed` and `--run FILE`, which saves after each pass and goes on from there. `vein COMMAND --help` explains each.

The exit status is 0 for success, 1 for a failure with its reason, and 2 for a mistyped command.

```sh
python examples/shapes.py build/shapes
python examples/detector.py build/shapes build/detector.safetensors
build/vein info build/detector.safetensors
```

```text
...input        128 x 128 x 3 (height x width x channels)
...
```

## C

[`vein.h`](../../sdk/include/vein.h) explains every argument. The rules:

- **Success is `VEIN_OK`, which is 1.** 0 means that the call was abandoned. Test `status == VEIN_OK`.
- Buffers are yours, as a pointer and a count. libvein keeps no pointer after a call.
- A model, video or trainer serves one thread at a time; a second caller gets `VEIN_E_HANDLE`. Load the file once for each thread.
- Functions marked ● are also in `vein.wasm`.

| Function | What it does |
|---|---|
| `vein_abi_version` ● | Version of the interface: major in the high 16 bits |
| `vein_model_load` ● | Loads a file from memory |
| `vein_model_load_device` ● | Loads a model with automatic or CPU execution. Explicit GPU requests return an unsupported status. |
| `vein_model_load_engine` | The same with a chosen engine |
| `vein_model_engine` | Which engine runs it |
| `vein_model_shape` ● | Input and output size |
| `vein_model_output_shape` ● | Size of any output, and how many there are |
| `vein_model_note` ● | Preparation, meaning of the answer, or class names |
| `vein_model_run` ● | Prepared numbers in, numbers out |
| `vein_model_output` ● | Another output of the last run |
| `vein_model_predict` ● | Pixels in, `vein_item`s out |
| `vein_model_predict_file` | A picture file in, `vein_item`s out |
| `vein_model_prepare` | A picture file in, prepared numbers out |
| `vein_model_free` ● | |
| `vein_video_open` ● | A video on a model, following objects if you like |
| `vein_video_next` ● | One frame in, `vein_item`s out |
| `vein_video_free` ● | |
| `vein_image_size` | Width and height from the header of a file |
| `vein_image_decode_rgba` | Pixels, in the size you want |
| `vein_image_load` | Decodes, varies and prepares a picture for training |
| `vein_trainer_open` | Starts or goes on with training |
| `vein_trainer_shape` | Sizes and steps taken |
| `vein_trainer_set_trained` | Freezes or trains tensors by the start of their name |
| `vein_trainer_new_head` | A fresh last layer |
| `vein_trainer_add_lora` | Small matrices beside frozen layers |
| `vein_trainer_set_note` | What the saved file says |
| `vein_trainer_learn_classes` | One step of a classifier |
| `vein_trainer_learn_objects` | One step of a detector |
| `vein_trainer_model` | The network as it is, as a model |
| `vein_trainer_export` | The network as a file |
| `vein_trainer_free` | |
| `vein_file_convert` | One kind of file into another |
| `vein_file_reference` | A network with fresh weights |

`blood_last_trap_code` and `blood_last_trap_msg` tell why a call returned 0.

| Status | Value | Meaning |
|---|---|---|
| `VEIN_OK` | 1 | |
| `VEIN_TRAPPED` | 0 | Abandoned: no memory, or a bug worth reporting |
| `VEIN_E_ARGUMENT` | -1 | A size or count doesn't fit |
| `VEIN_E_HANDLE` | -2 | Unknown, freed, or in use by another thread |
| `VEIN_E_BUFFER` | -3 | An output buffer is too small |
| `VEIN_E_GRAPH` | -4 | The file says too little about the network, or something unknown |
| `VEIN_E_SHAPE` | -5 | A tensor doesn't fit its layer |
| `VEIN_E_TENSOR` | -6 | A tensor is missing |
| `VEIN_E_WEIGHTS` | -7 | Not a valid model file |
| `VEIN_E_IMAGE` | -8 | A damaged picture |
| `VEIN_E_UNSUPPORTED` | -9 | A kind of picture or a feature that isn't supported |
| `VEIN_E_LIMIT` | -10 | Too many pixels, or too many open handles |

## JavaScript

`instantiate(bytes)` returns an object whose `load(file)` returns a model. [`vein.d.ts`](../../sdk/wasm/vein.d.ts) has the types.

| Member of a model | Meaning |
|---|---|
| `predict({ data, width, height }, { minScore, limit })` | Classes or objects: `box`, `score`, `classId`, `label`, `track` |
| `video({ follow, limit })` | Then `next(frame, minScore)` and `free()` |
| `run(input, batch)`, `runAll(input, batch)` | `Float32Array` in and out |
| `inputShape`, `outputShape`, `outputShapes`, `labels`, `preprocess`, `postprocess` | |
| `free()` | JavaScript doesn't do this by itself |

## Blood

| Package | What it holds |
|---|---|
| `vein` (`core/`) | Tensors, `Model`, `Infer`, `Tape`, `Net`, losses, optimisers, LoRA, `CustomBlock` |
| `vein.io` (`io/`) | Model files |
| `vein.cv` (`cv/`) | Filters, warps, preparation, boxes, tracking, labels, augmentation |
| `vein.models` (`models/`) | Reference networks and the FCOS detector |

`blood map core --docs` lists a package with its documentation, and `blood show --docs vein.cv.nms` prints one definition. The [README](../../README.md#in-blood) has examples.


### LOFOP interoperability

- `Adapter.from_lofop` accepts a compatible model and returns a `Model`.
- `Dataset.from_lofop` accepts a loaded LOFOP dataset for box detection or classification.
- `load` accepts `device="auto"` or `device="edge"`. Explicit GPU requests currently fail.

- `VideoStream` is the public alias for `Video`.
- The C header provides `vein_model_load_device`. Blood provides `Model.load_device`. Both reject explicit GPU requests in the current build.
