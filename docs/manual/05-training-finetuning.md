# 5. Training and fine-tuning

Vein trains on the processor, without PyTorch. That suits fine-tuning and small networks. For a large network from scratch use PyTorch on a GPU: on the same processor PyTorch is several times faster, as [BENCHMARKS.md](../BENCHMARKS.md) shows.

This page starts with some pictures, and a network that already knows something about them:

```sh
python examples/shapes.py build/shapes
build/vein train build/shapes/sorted build/base.safetensors --net resnet18 --size 64 --epochs 4 --batch 8
```

```text
...48 pictures, 2 classes, 24 steps
...
wrote build/base.safetensors
```

In real life this is a network trained on a large set of pictures, [exported from PyTorch](03-pytorch-to-vein.md).

## 1. Teach it new classes on the command line

```sh
build/vein finetune build/base.safetensors build/shapes/sorted build/mine.safetensors --epochs 4 --rate 0.01 --batch 8 --vary flip
build/vein eval build/mine.safetensors build/shapes/sorted
```

```text
...pictures  48
top-1     ...
top-5     ...
```

By default only a new last layer is trained and everything else is frozen, which is quick and needs few pictures. `--all` trains every layer, and `--lora 8` trains small matrices beside every layer.

To score a model honestly, use pictures that it wasn't trained on.

## 2. The same in Python

```python
import vein

photos = vein.ImageFolder("build/shapes/sorted")
steps = "resize 64 64;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"
loader = vein.DataLoader(photos, (64, 64), steps, batch_size=8, seed=1)

tuner = vein.FineTuner("build/base.safetensors", photos.classes)
losses = tuner.fit(loader, epochs=4, rate=1e-2)
print(losses[-1] < losses[0])
```

```text
True
```

`fit` warms the rate up, lets it fall in a cosine to almost zero, and returns the mean loss of each pass.

## 3. A second round, on every layer

When the new layer has settled, let the others adapt at a much lower rate:

```python
tuner.unfreeze()
tuner.fit(loader, epochs=2, rate=1e-4)

with tuner.model() as net:
    print(vein.accuracy(net, loader) > 0.9)
tuner.save("build/tuned.safetensors")    # or .onnx, .gguf, .vein
```

```text
True
```

`freeze("layer1")` and `unfreeze("layer4")` choose by the start of a tensor's name. The names are those of PyTorch.

## 4. LoRA

LoRA leaves the weights as they are and trains two small matrices beside each layer. The saved file holds the sum, so it runs like any other.

```python
with vein.FineTuner("build/base.safetensors", photos.classes, lora=8) as tuner:
    tuner.fit(loader, epochs=2, rate=1e-3)
    tuner.save("build/lora.safetensors")
```

## 5. Your own loop

`step` is one step on one batch. `fit` is a loop around it.

```python
trainer = vein.Trainer("build/base.safetensors", rule="sgd", momentum=0.9, clip=5.0, smoothing=0.1)
for images, labels in loader:
    loss = trainer.step(images, labels, rate=1e-3)
print(trainer.steps)
```

```text
6
```

| Setting | Meaning |
|---|---|
| `rule` | `"adamw"` or `"sgd"` |
| `decay` | Weight decay |
| `average` | Keeps a running average of the weights, such as `0.999`; models and files then hold the average |
| `clip` | Shortens gradients that are longer |
| `smoothing` | Takes this share of the certainty out of the labels |

## 6. Stop and go on

A run saved as `"run"` also holds the optimiser and the step count. Going on from it gives the same bytes as never stopping.

```python
trainer.save("build/run.vein", "run")

again = vein.Trainer("build/run.vein")
print(again.steps)
```

```text
6
```

On the command line, `--run FILE` saves after every pass and goes on from the file if it exists, so the same command also continues after a crash:

```sh
build/vein train build/shapes/sorted build/long.safetensors --net mobilenet_v3_small --size 64 --epochs 2 --batch 8 --run build/long.run
```

```text
...wrote build/long.safetensors
```

## 7. A detector

Give it a COCO file and the folder of its pictures. The network's sides must be multiples of 128.

```sh
build/vein train build/shapes/labels.json build/boxes.safetensors --images build/shapes/photos --net fcos_resnet18 --size 128 --epochs 1 --batch 4
```

```text
24 pictures, 2 classes, 6 steps
...
wrote build/boxes.safetensors
```

One pass is only enough to see that it runs. `build/vein finetune` with a COCO file trains a detector further; its classes stay as they are.

## 8. A layer of your own

You can add a layer that Vein has never heard of without changing Vein. You keep it in your own repository, public or private, with Vein as a submodule. These commands start one from a published example, the residual block of ConvNeXt ([Liu et al., 2022](https://arxiv.org/abs/2201.03545)):

```sh
(
    cd build
    mkdir my-block && cd my-block && git init -q
    git submodule add https://github.com/welldropp/vein.git vein
    cp -r vein/examples/custom_block/block vein/examples/custom_block/tune vein/examples/custom_block/lib .
    cp vein/examples/custom_block/template/workspace.blood .
    cp vein/examples/custom_block/template/gitignore .gitignore
    blood test block tune
    blood run tune.main -- tuned.safetensors
)
```

```text
...failed=0...
```

The last command trains a small network with the block, freezes its first layer and teaches it a second task. Then put your own layer in:

1. **`forward`** in `block/block.blood` computes the output with the operations of `vein.Tape`. They know their gradients, so you write none.
2. **`shape`** says which sizes it accepts. The sizes come from a file that may be damaged, so return `.None` for anything `forward` can't handle.
3. **`add`** names the weights and sets their first values. With the names of your PyTorch module, its checkpoints load.
4. **`sizes()`** in `block/block_tests.blood` lists the sizes to test. The tests compare every gradient with a measured slope.

`blood build convnext.lib` gives you a library and a browser module with your layer inside; the functions are those of `vein.h`. [`examples/custom_block`](../../examples/custom_block/README.md) has the details.

## If something goes wrong

| You see | Do this |
|---|---|
| `FloatingPointError: the loss is nan` | Lower the rate, or set `clip` to 1 to 10 |
| The loss doesn't fall | Try ten times the rate, then a tenth. Check the labels: `photos.classes` |
| Good loss, but `vein eval` or `accuracy` is poor even on the same pictures | A new network with batch norm needs some 100 steps before its running averages settle, in PyTorch too. Train more passes, or use smaller batches |
| Good loss, bad answers on new pictures | Too few pictures: use `vary`, freeze more, train fewer passes |
| `vein_trainer_learn_classes: ... (status -1)` | A label is not below the number of classes, or batch norm got a single picture. Use `drop_last=True` |
| It is slow | Train only the last layer first, use a smaller `--size`, or train in PyTorch and export |

Next: [WebAssembly](06-webassembly-edge.md)
