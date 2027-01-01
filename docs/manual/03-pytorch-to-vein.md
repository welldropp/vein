# 3. From PyTorch to Vein

Train in PyTorch, export once, and run the same file from Python, C, the command line and the browser. The exporter checks every layer: if Vein can't reproduce one, you get an error instead of a file with different answers.

In the environment from the installation guide, install the packages used by the export examples.

```sh
pip install torch torchvision safetensors
```

## 1. Export a network with its preparation

A network expects pictures prepared the way it was trained. Write that into the file with `preprocess`, and no program has to repeat it.

```python
import numpy as np, torch, torchvision, vein

torch.manual_seed(0)
model = torchvision.models.resnet18(num_classes=3).eval()    # yours, with trained weights
steps = "resize 256;crop 224 224;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"
vein.export(model, (3, 224, 224), "build/resnet.safetensors",
            preprocess=steps, postprocess="classify", labels=["cat", "dog", "bird"])

with vein.load("build/resnet.safetensors") as net:
    print(net.input_shape, net.output_shape, net.labels)
```

```text
(224, 224, 3) (1, 1, 3) ['cat', 'dog', 'bird']
```

`(3, 224, 224)` is PyTorch's order: channels, height, width. Vein's own order is height, width, channels.

For torchvision's trained weights, use `resnet18(weights="DEFAULT")`. The steps above are the ones those weights need.

## 2. Compare the two

Always do this once with a new network.

```python
def largest_difference(model, path, shape):
    x = torch.randn(2, *shape)
    with torch.inference_mode():
        theirs = model(x).numpy()
    with vein.load(path) as net:
        ours = net.run(x.permute(0, 2, 3, 1))    # Vein takes NHWC
    return np.abs(ours.reshape(theirs.shape) - theirs).max() / np.abs(theirs).max()

print(largest_difference(model, "build/resnet.safetensors", (3, 224, 224)) < 1e-4)
```

```text
True
```

## 3. MobileNet and Vision Transformer

The same call exports them.

```python
mobile = torchvision.models.mobilenet_v2(num_classes=3).eval()
vein.export(mobile, (3, 224, 224), "build/mobile.safetensors", preprocess=steps)
print(largest_difference(mobile, "build/mobile.safetensors", (3, 224, 224)) < 1e-4)

vit = torchvision.models.VisionTransformer(
    image_size=96, patch_size=16, num_layers=2, num_heads=4, hidden_dim=64, mlp_dim=128, num_classes=3).eval()
torch.nn.init.normal_(vit.heads.head.weight)    # torchvision starts it at 0, and then every answer is 0
vein.export(vit, (3, 96, 96), "build/vit.safetensors", preprocess="resize 96 96;mean 0.5;std 0.5")
print(largest_difference(vit, "build/vit.safetensors", (3, 96, 96)) < 1e-4)
```

```text
True
True
```

## 4. An FCOS detector

Vein's FCOS networks use torchvision's names for their tensors. So for a detector trained in torchvision you don't trace anything: you make the same network in Vein and put your weights into its file.

```python
from safetensors import safe_open
from safetensors.torch import save_file
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.fcos import FCOS
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

SIDE, CLASSES = 256, 2
body = torchvision.models.resnet18()
backbone = BackboneWithFPN(body, {"layer2": "0", "layer3": "1", "layer4": "2"}, [128, 256, 512], 256,
                           extra_blocks=LastLevelP6P7(256, 256))
detector = FCOS(backbone, CLASSES, min_size=SIDE, max_size=SIDE).eval()    # yours, trained

with open("build/plain", "wb") as f:
    f.write(vein.reference("fcos_resnet18", CLASSES, (SIDE, SIDE)))
with safe_open("build/plain", "pt") as f:
    notes, names = f.metadata(), set(f.keys())

mine = {k: v.contiguous() for k, v in detector.state_dict().items() if "num_batches" not in k}
assert set(mine) == names
notes |= {
    "vein.pre": f"letterbox {SIDE} {SIDE} 0;mean 0.485 0.456 0.406;std 0.229 0.224 0.225",
    "vein.post": "fcos lowest=0.2 overlap=0.6 offset=0",    # torchvision puts its points at 0
    "vein.labels": "box\nbar",
}
save_file(mine, "build/fcos.safetensors", metadata=notes)

with vein.load("build/fcos.safetensors") as net:
    print(net.output_shape, net.labels)
```

```text
(1, 1364, 7) ['box', 'bar']
```

- The sides must be multiples of 128. `fcos_resnet50` works the same way.
- torchvision puts the picture into the top left corner and fills the rest with zeros after `mean` and `std`; `letterbox` puts it in the middle on a grey value you choose. A trained detector hardly notices, but its scores aren't identical.
- The boxes of the network itself equal torchvision's: `tests/python/test_models.py` checks it.

## 5. ONNX instead

If you already have an ONNX file, load it directly or turn it into Vein's format, which the browser needs:

```python
vein.convert("build/mobile.safetensors", "build/mobile.onnx")    # the ending decides the kind
with vein.load("build/mobile.onnx") as net:
    print(net.output_shape)
```

```text
(1, 1, 3)
```

```sh
build/vein export build/mobile.onnx build/again.safetensors
```

```text
wrote build/again.safetensors, ... bytes
```

A file from `torch.onnx.export` works too, if its input has a fixed size. It says nothing about preparation or class names, so export from PyTorch when you can.

## 6. Half the size

```python
import os
vein.export(mobile, (3, 224, 224), "build/half.safetensors", "f16", preprocess=steps)
print(round(os.path.getsize("build/half.safetensors") / os.path.getsize("build/mobile.safetensors"), 1))
```

```text
0.5
```

Weights are stored as 16-bit numbers and widened when loaded, so the file shrinks, but neither speed nor memory changes.

## Going back

The file is an ordinary safetensors file with PyTorch's names, also after fine-tuning in Vein:

```python
from safetensors.torch import load_file

print(mobile.load_state_dict(load_file("build/mobile.safetensors")))
```

```text
<All keys matched successfully>
```

## If something goes wrong

| You see | Do this |
|---|---|
| `ExportError` naming a layer | Vein can't run it. [FORMAT.md](../FORMAT.md) lists every layer; [page 5](05-training-finetuning.md#8-a-layer-of-your-own) shows how to add one |
| `ExportError` about control flow or a size | The network's path may depend on its input only through its shape. Take an `if` on values out of `forward` |
| Right classes in PyTorch, wrong ones in Vein | The `preprocess` steps differ from your training. Compare `net.prepare("photo.jpg")` with your own tensor |
| `expected (N, 224, 224, 3) in NHWC` | Add `.permute(0, 2, 3, 1)` |
| ONNX file refused | A transformer from another program, a quantised network or a free input size. Export from PyTorch instead |

Next: [Data loaders and video](04-dataloaders-video.md)
