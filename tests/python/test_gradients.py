"""Every gradient of the MNIST network must match PyTorch to 1e-5 (absolute)."""
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from conftest import blood

TOLERANCE = 1e-5
SHAPES = [(9, 8), (8,), (72, 16), (16,), (784, 10), (10,)]


def test_gradients_match_pytorch(tmp_path):
    blood("vis.gradcheck.main", "-o", tmp_path / "gradcheck")
    subprocess.run([str(tmp_path / "gradcheck")], cwd=tmp_path, check=True)
    data = np.fromfile(tmp_path / "grads.bin", "<f4")
    at = 0

    def take(*shape):
        nonlocal at
        n = int(np.prod(shape))
        at += n
        return torch.tensor(data[at - n : at].copy()).reshape(shape)

    p = [take(*s).requires_grad_() for s in SHAPES]
    x = take(8, 28, 28, 1).requires_grad_()
    loss = take(1)
    want = [take(*s) for s in SHAPES] + [take(8, 28, 28, 1)]
    assert at == len(data)

    def block(v, w, b):
        w = w.reshape(3, 3, v.shape[1], -1).permute(3, 2, 0, 1)
        return F.max_pool2d(F.relu(F.conv2d(v, w, b, padding=1)), 2)

    h = block(block(x.permute(0, 3, 1, 2), p[0], p[1]), p[2], p[3])
    out = F.cross_entropy(h.permute(0, 2, 3, 1).flatten(1) @ p[4] + p[5], torch.tensor([3, 1, 4, 1, 5, 9, 2, 6]))
    out.backward()
    assert abs(out.item() - loss.item()) < TOLERANCE
    for got, ref in zip(want, [*p, x]):
        assert ref.grad.abs().max() > 1e-3  # a zero gradient would pass for the wrong reason
        assert (got - ref.grad).abs().max() < TOLERANCE
