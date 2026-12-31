# Model file format

A Vein model is an ordinary safetensors file with two metadata entries, and an optional third. Tensors keep PyTorch's names and layout, so the file also loads with `load_state_dict`. `export_model` writes these files; you can write one by hand.

```text
vein.input = "224 224 3"
vein.graph = "conv2d a.weight a.bias s=2 p=3;batchnorm b.weight b.bias b.running_mean b.running_var;relu;conv2d c.weight -;add @3 @4"
```

- `vein.input` is height, width and channels.
- Steps in `vein.graph` are separated by `;`. The last step's result is the output.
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
| `linear W B` | | Flattens each image first, in PyTorch's channel-first order |
| `dense W B` | | At every position, over channels |
| `add` `mul` | | Two or more values of one shape; `mul` also takes one value per channel |
| `concat` | | Joins channels |
| `upsample` | `by` (2), `smooth` (0) | Nearest, or bilinear with `smooth=1` (`align_corners=False`) |
| `tokens` | | Pixels become a row of tokens |
| `prepend P` | | Puts stored tokens in front |
| `addparam P` | | Adds a stored tensor of the same shape |
| `take` | `i` (0) | Keeps one token |
| `attention QKV QKVB OUT OUTB` | `heads` (1) | Self-attention, in the layout of `nn.MultiheadAttention` |
| `softmax` | | Over channels |
| `custom ID P...` | | Handed to `CustomBlock` with those tensors |

`F32`, `F16` and `BF16` tensors are read; all are widened to `f32`. Input and output are NHWC.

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
