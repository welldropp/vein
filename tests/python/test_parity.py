"""Every operation, against PyTorch: the output, and the gradient of every input."""
import math
import subprocess

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import blood
from safetensors.torch import load_file

TOLERANCE = 1e-5


@pytest.fixture(scope="session")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("parity")
    blood("vein.parity.main", "-o", out / "parity")
    subprocess.run([str(out / "parity"), str(out / "report")], check=True)
    return load_file(out / "report")


def nchw(x):
    return x.permute(0, 3, 1, 2)


def nhwc(x):
    return x.permute(0, 2, 3, 1)


def conv(**kw):
    """Vein's weights are [height, width, in, out]; PyTorch's are [out, in, height, width]."""
    return lambda x, w, b=None: nhwc(F.conv2d(nchw(x), w.permute(3, 2, 0, 1), b, **kw))


def conv_transposed(**kw):
    return lambda x, w, b: nhwc(F.conv_transpose2d(nchw(x), w.permute(3, 2, 0, 1), b, **kw))


def on_nchw(f):
    return lambda x: nhwc(f(nchw(x)))


def attention(q, k, w, heads, bias, mask=None):
    e = q.shape[-1]
    if bias:
        wq, bq, wk, bk, wv, bv, wo, bo = w
        b_in = torch.cat([bq, bk, bv])
    else:
        (wq, wk, wv, wo), b_in, bo = w, None, None
    out, _ = F.multi_head_attention_forward(
        q.transpose(0, 1), k.transpose(0, 1), k.transpose(0, 1), e, heads, torch.cat([wq.T, wk.T, wv.T]), b_in,
        None, None, False, 0.0, wo.T, bo, need_weights=False, attn_mask=mask)
    return out.transpose(0, 1)


def focal(x, y, alpha=0.25, gamma=2.0):
    p = x.sigmoid()
    miss = p * (1 - y) + (1 - p) * y
    return ((alpha * y + (1 - alpha) * (1 - y)) * miss**gamma * F.binary_cross_entropy_with_logits(x, y, reduction="none")).mean()


def dice(x, y):
    p = x.sigmoid()
    return 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)


LABELS = torch.tensor([0, 1, 2, 3, 4, 3, 2, 1])
CASES = {
    "conv": conv(padding=1),
    "conv_strided": conv(stride=2, padding=1),
    "conv_dilated": conv(padding=2, dilation=2),
    "conv_grouped": conv(padding=1, groups=4),
    "conv_depthwise": conv(stride=2, padding=2, groups=8),
    "conv_multiplier": conv(groups=8),
    "conv_pointwise": conv(),
    "conv_wide_pad": conv(padding=6, dilation=5),
    "conv_wide_pad_grouped": conv(padding=6, stride=2, groups=2),
    "conv_depthwise_dense": conv(padding=1, groups=8),
    "conv_deep": conv(padding=1),
    "conv_uneven": conv(stride=(2, 1), padding=(1, 4), dilation=(1, 2)),
    "conv_uneven_grouped": conv(stride=(1, 3), padding=(0, 2), dilation=(2, 1), groups=4),
    "conv_uneven_depthwise": conv(stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=8),
    "conv_oblong": conv(),
    "conv_transposed": conv_transposed(stride=2, padding=1, output_padding=1),
    "conv_transposed_grouped": conv_transposed(stride=2, padding=1, groups=2),
    "pool_max_2x2": on_nchw(lambda x: F.max_pool2d(x, 2)),
    "pool_max_3x3": on_nchw(lambda x: F.max_pool2d(x, 3, 2, 1)),
    "pool_max_adaptive": on_nchw(lambda x: F.adaptive_max_pool2d(x, (4, 3))),
    "pool_max_global": on_nchw(lambda x: F.adaptive_max_pool2d(x, 1)),
    "pool_average_2x2": on_nchw(lambda x: F.avg_pool2d(x, 2)),
    "pool_average_3x3": on_nchw(lambda x: F.avg_pool2d(x, 3, 2, 1)),
    "pool_average_adaptive": on_nchw(lambda x: F.adaptive_avg_pool2d(x, (4, 3))),
    "pool_average_global": on_nchw(lambda x: F.adaptive_avg_pool2d(x, 1)),
    "pool_max_uneven": on_nchw(lambda x: F.max_pool2d(x, (3, 2), (1, 2), (1, 1), (2, 3))),
    "pool_average_uneven": on_nchw(lambda x: F.avg_pool2d(x, (3, 5), (2, 1), (1, 2))),
    "pool_average_inside": on_nchw(lambda x: F.avg_pool2d(x, (3, 5), (2, 1), (1, 2), count_include_pad=False)),
    "upsample_nearest": on_nchw(lambda x: F.interpolate(x, scale_factor=3)),
    "upsample_bilinear": on_nchw(lambda x: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)),
    "upsample_bilinear_3": on_nchw(lambda x: F.interpolate(x, scale_factor=3, mode="bilinear", align_corners=False)),
    "relu6": lambda x: F.relu6(4 * x),
    "gelu_tanh": lambda x: F.gelu(4 * x, approximate="tanh"),
    "hardswish": lambda x: F.hardswish(4 * x),
    "hardsigmoid": lambda x: F.hardsigmoid(4 * x),
    "rms_norm": lambda x, w: F.rms_norm(x, (24,), w, 1e-6),
    "relu": F.relu,
    "leaky_relu": lambda x: F.leaky_relu(x, 0.1),
    "gelu": F.gelu,
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "square": torch.square,
    "affine": lambda x: 0.25 - 1.5 * x,
    "sqrt": lambda x: (x * x + 0.5).sqrt(),
    "layer_norm": lambda x, w, b: F.layer_norm(x, (24,), w, b),
    "group_norm": lambda x, w, b: nhwc(F.group_norm(nchw(x), 4, w, b)),
    "linear": lambda x, w, b: F.linear(x, w.T, b),
    "embedding": lambda w: F.embedding(torch.tensor([3, 0, 9, 3, 7]), w),
    "attention": lambda q, k, *w: attention(q, k, w, 4, True),
    "attention_causal": lambda x, *w: attention(x, x, w, 3, False, torch.full((6, 6), -math.inf).triu(1)),
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "div": lambda a, b: a / (b * b + 1),
    "matmul": torch.matmul,
    "matmul_large": torch.matmul,
    "sum": lambda x: x.sum((0, 2)),
    "mean": lambda x: x.mean(1),
    "reshape": lambda x: x.reshape(2, 30),
    "permute": lambda x: x.permute(3, 1, 0, 2),
    "slice": lambda x: x[:, 2:7],
    "concat": lambda *x: torch.cat(x, 1),
    "softmax": lambda x: x.softmax(-1),
    "loss_mse": F.mse_loss,
    "loss_l1": F.l1_loss,
    "loss_huber": lambda x, y: F.huber_loss(x, y, delta=0.6),
    "loss_smooth_l1": lambda x, y: F.smooth_l1_loss(x, y, beta=0.4),
    "loss_bce": F.binary_cross_entropy_with_logits,
    "loss_focal": focal,
    "loss_dice": dice,
    "loss_cross_entropy": lambda x: F.cross_entropy(x, LABELS),
    "loss_label_smoothing": lambda x: F.cross_entropy(x, LABELS, label_smoothing=0.1),
    "loss_triplet": lambda a, p, n: F.triplet_margin_loss(a, p, n, margin=1.0),
}
# Adding the same bias to every key shifts all scores of a query equally, and softmax ignores that.
ALWAYS_ZERO = {("attention", 5)}
TAKES_TARGET = {"loss_mse", "loss_l1", "loss_huber", "loss_smooth_l1", "loss_bce", "loss_focal", "loss_dice"}


def close(got, want, what):
    assert got.shape == want.shape, what
    worst = (got - want).abs().max().item()
    assert worst < TOLERANCE, f"{what}: off by {worst:.2e}"


@pytest.mark.parametrize("name", CASES)
def test_operation(report, name):
    inputs = [report[f"{name}/in{i}"].requires_grad_() for i in range(20) if f"{name}/in{i}" in report]
    assert inputs
    extra = [report["target"]] if name in TAKES_TARGET else []
    out = CASES[name](*inputs, *extra)
    close(report[f"{name}/out"], out.detach(), "output")
    grads = torch.autograd.grad((out * report[f"{name}/mix"]).sum(), inputs)
    for i, want in enumerate(grads):
        # A gradient that is zero by accident would pass for the wrong reason.
        assert (want.abs().max() > 1e-3) != ((name, i) in ALWAYS_ZERO)
        close(report[f"{name}/grad{i}"], want, f"gradient {i}")


def test_no_operation_is_left_out(report):
    assert {k.split("/")[0] for k in report if "/mix" in k} - {"batch_norm"} == set(CASES)


@pytest.mark.parametrize("name", ["iou", "giou", "diou", "ciou"])
def test_box_loss(report, name):
    import torchvision.ops as ops

    x, y = report[f"box_{name}/in0"].double().requires_grad_(), report["boxes"].double()
    if name == "iou":
        want = (1 - ops.box_iou(x, y).diagonal()).mean()
    else:
        f = {"giou": ops.generalized_box_iou_loss, "diou": ops.distance_box_iou_loss, "ciou": ops.complete_box_iou_loss}[name]
        want = f(x, y, reduction="mean")
    assert (ops.box_iou(x, y).diagonal() == 0).sum() >= 3  # the hard case is there
    close(report[f"box_{name}/out"].double(), want.detach(), "loss")
    (grad,) = torch.autograd.grad(want, [x])
    assert grad.abs().max() > 1e-3
    close(report[f"box_{name}/grad0"].double(), grad, "gradient")


def test_batch_norm_in_both_modes(report):
    r = lambda k: report[f"batch_norm/{k}"]  # noqa: E731
    bn = torch.nn.BatchNorm2d(6)
    bn.load_state_dict({**bn.state_dict(), "weight": r("weight"), "bias": r("bias")})
    for i in range(3):
        x = r(f"in{i}").requires_grad_()
        out = nhwc(bn(nchw(x)))
        close(r(f"out{i}"), out.detach(), f"training output {i}")
        grads = torch.autograd.grad((out * r(f"mix{i}")).sum(), [x, bn.weight, bn.bias])
        for name, want in zip(["grad", "weight_grad", "bias_grad"], grads):
            assert want.abs().max() > 1e-3
            close(r(f"{name}{i}"), want, f"{name} {i}")
    assert (bn.running_var - 1).abs().min() > 0.01  # the statistics really moved
    close(r("mean"), bn.running_mean, "running mean")
    close(r("var"), bn.running_var, "running variance")
    with torch.no_grad():
        close(r("out3"), nhwc(bn.eval()(nchw(r("in3")))), "inference output")


def test_tensor_reductions(report):
    x = report["tensor_max/in0"]
    assert torch.equal(report["tensor_max/out"], x.amax((0, 2)))
    close(report["tensor_softmax/out"], x.softmax(1), "softmax on a middle axis")


OPTIMISERS = {
    "sgd": lambda p: torch.optim.SGD(p, 0.02),
    "momentum": lambda p: torch.optim.SGD(p, 0.02, momentum=0.9, weight_decay=0.01),
    "nesterov": lambda p: torch.optim.SGD(p, 0.02, momentum=0.9, weight_decay=0.01, nesterov=True),
    "adam": lambda p: torch.optim.Adam(p, 0.02),
    "adamw": lambda p: torch.optim.AdamW(p, 0.02, weight_decay=0.05),
    "rmsprop": lambda p: torch.optim.RMSprop(p, 0.02, alpha=0.95, momentum=0.8, weight_decay=0.01),
}


@pytest.mark.parametrize("name", OPTIMISERS)
def test_optimiser(report, name):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    holder = torch.nn.Module()
    holder.p = torch.nn.Parameter(report["optim/start"].clone())
    opt = OPTIMISERS[name]([holder.p])
    ema, swa = AveragedModel(holder, multi_avg_fn=get_ema_multi_avg_fn(0.9)), AveragedModel(holder)
    for g in report["optim/grads"]:
        holder.p.grad = g.clone()
        opt.step()
        ema.update_parameters(holder)
        swa.update_parameters(holder)
    assert (holder.p - report["optim/start"]).abs().max() > 0.05
    close(report[f"optim/{name}"], holder.p.detach(), "parameters")
    close(report[f"optim/{name}_ema"], ema.module.p.detach(), "exponential average")
    close(report[f"optim/{name}_swa"], swa.module.p.detach(), "plain average")


def test_gradient_clipping(report):
    p = torch.nn.Parameter(report["optim/start"].clone())
    p.grad = report["optim/grads"][0].clone()
    norm = torch.nn.utils.clip_grad_norm_([p], 0.5)
    assert norm > 0.5
    close(report["optim/norm"], norm.detach().reshape(1), "norm")
    close(report["optim/clipped"], p.grad, "clipped gradient")


@pytest.mark.parametrize("name,make", [
    ("step", lambda o: torch.optim.lr_scheduler.StepLR(o, 7, 0.5)),
    ("cosine", lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, 30, 0.001)),
    ("warmup", lambda o: torch.optim.lr_scheduler.LinearLR(o, 0.2, 1.0, 4)),
])
def test_schedule(report, name, make):
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], 0.1)
    scheduler, want = make(opt), []
    for _ in range(30):
        want.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    assert np.abs(report[f"schedule/{name}"].numpy() - np.array(want)).max() < 1e-7
