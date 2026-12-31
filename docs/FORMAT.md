# Model file format

A Vein model is an ordinary safetensors file with two metadata entries, and four optional ones. Tensors keep PyTorch's names and layout, so the file also loads with `load_state_dict`. `export_model` writes these files; you can write one by hand.

```text
vein.input = "224 224 3"
vein.graph = "conv2d a.weight a.bias s=2 p=3;batchnorm b.weight b.bias b.running_mean b.running_var;relu;conv2d c.weight -;add @3 @4"
```

- `vein.input` is height, width and channels.
- Steps in `vein.graph` are separated by `;`. The last step's result is the output, unless `vein.outputs` names others, such as `"@4 @2"`. The first one named is what a plain run returns.
- A step is an operation, then tensor names, then `key=value` settings, then `@N` for each value it reads.
- `@0` is the input image and `@N` is the result of step N, counting from 1. Without `@`, a step reads the step before it.
- `-` stands for a missing bias (zeros) or a missing scale (ones).
- A pair such as `s=2,1` is height then width; `s=2` means both.
- An unknown operation, setting or tensor name is an error.

| Step | Settings (default) | Meaning |
|---|---|---|
| `conv2d W B` | `s` (1), `p` (keeps the size; odd kernels only), `d` (1), `g` (1) | Convolution with stride, padding, dilation and groups |
| `relu` `relu6` `silu` `gelu` `gelutanh` `sigmoid` `tanh` `hardswish` `hardsigmoid` | | Activations |
| `maxpool` | `k`, `s` (k), `p` (0), `d` (1) | `maxpool2` is short for `maxpool k=2` |
| `avgpool` | `k`, `s` (k), `p` (0), `pad` (1) | `pad=0` leaves padding out of the average |
| `adaptiveavg` | `o` (1) | Averages to a fixed size |
| `batchnorm W B MEAN VAR` | `eps` (1e-5), `momentum` (0.1) | Uses the running statistics; merged into the convolution before it when possible. Training uses the batch and moves the statistics by `momentum` |
| `affine W B` | | `x * W + B` for each channel |
| `layernorm W B` | `eps` (1e-5) | Over channels |
| `rmsnorm W` | `eps` (1e-6) | Over channels |
| `groupnorm W B` | `g` (1), `eps` (1e-5) | Over the whole image, for each of `g` groups of channels |
| `linear W B` | | Flattens each image first, in PyTorch's channel-first order |
| `dense W B` | | At every position, over channels |
| `add` `mul` | | Two or more values of one shape; `mul` also takes one value per channel |
| `concat` | | Joins channels |
| `join` | | Joins rows of tokens end to end |
| `upsample` | `by` (2), `smooth` (0) | Nearest, or bilinear with `smooth=1` (`align_corners=False`) |
| `tokens` | | Pixels become a row of tokens |
| `prepend P` | | Puts stored tokens in front |
| `addparam P` | | Adds a stored tensor of the same shape |
| `take` | `i` (0) | Keeps one token |
| `attention QKV QKVB OUT OUTB` | `heads` (1) | Self-attention, in the layout of `nn.MultiheadAttention` |
| `softmax` | | Over channels |
| `custom ID P...` | | Handed to `CustomBlock` with those tensors |

`F32`, `F16` and `BF16` tensors are read; all are widened to `f32`. Input and output are NHWC.

## Other files

| File | Read by | Written by |
|---|---|---|
| Safetensors, as above | everything | `export_model`, `Net.to_bytes` (`F32` or `F16`) |
| `.vein` | everything | `Net.save`, `vein.io.seal` |
| GGUF 2 and 3 | `libvein`, `vein.to_plain` | `vein.io.safetensors_to_gguf` |
| ONNX, opset 13 to 21 | `libvein`, `vein.to_plain` | `vein.to_onnx`, opset 18 |

The browser module reads only the first two, which keeps it small. In Blood, call `vein.to_plain` before `Model.load` or `Net.load`. PyTorch's pickle files (`.pt`, `.pth`) are never read, because opening one can run code.

**`.vein`** is a safetensors file behind 16 bytes: `VEIN`, version 1, the CRC-32 of the file, and a zero, each a little-endian `u32`. A changed byte is an error. `Net.save` also stores the optimiser, the averaged weights, the loss scale and any LoRA adapters, and the file still runs as an ordinary network.

**GGUF** holds the same tensors and the same metadata. Tensors have at most 4 dimensions and names of at most 63 bytes. Quantised tensors are refused.

**ONNX** files take `[n, 3, h, w]` like PyTorch, for any `n`, and pass `onnx.checker`. Weights are `F32`, unused integer tensors are left out, and the other `vein.` entries are kept as metadata. An output of token rows is `[n, channels, 1, tokens]`. Networks with custom blocks or unmerged adapters are refused.

Reading ONNX covers ordinary image networks with one input of fixed size, and one or more outputs: convolution, batch and layer normalisation, activations, pooling, resizing by whole numbers, joining, adding, scaling, and fully connected layers. Any other operator, or a setting Vein can't reproduce, is an error. Transformers are read only from files that Vein wrote.

## Reading the answer

`vein.post` says what the first output means, and `vein.labels` holds the names of the classes, one on each line. With `vein.pre` they let `predict` go from a picture to an answer in every language.

| `vein.post` | Meaning |
|---|---|
| `classify`, or nothing | One number per class; a softmax turns them into scores |
| `scores` | One number per class that already is a score |
| `fcos` | Rows of class scores, four distances and a centre score, as `vein.models.fcos` gives them. Settings: `lowest=` score, `overlap=` for removing doubles, `before=` and `most=` for how many boxes go in and come out, `offset=` of the points |

## Preparing pictures

`vein.pre` says how a picture becomes the input. `Model.prepare` in Python, `vein_model_prepare` in C and `vein.cv.Preprocess` in Blood run it.

```text
vein.pre = "resize 256;crop 224 224;mean 0.485 0.456 0.406;std 0.229 0.224 0.225"
```

| Step | Meaning |
|---|---|
| `resize N` | Shorter side to `N`, longer side in proportion, like torchvision's `Resize(N)` |
| `resize H W` | Exactly this size |
| `letterbox H W V` | Fits the whole picture inside, centred on a background of value `V` (0 to 255) |
| `crop H W` | The middle; a smaller picture gets a black border |
| `bgr` | Channels in blue, green, red order |
| `mean R G B` `std R G B` | Taken away after dividing by 255, then divided by; one number stands for all channels |

- Steps run in order and must end at the size in `vein.input`.
- `resize` and `letterbox` average (bilinear). A last word `bicubic` picks the other filter.
- A one-channel input gets a grey picture. Transparency is dropped.
- An unknown step or a number out of range is an error when the first picture is prepared.
- Results equal torchvision on Pillow 13 exactly. Older Pillow versions run the two resize passes in another order for some shapes, which changes some pixels by one level.
