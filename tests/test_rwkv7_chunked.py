import pytest
import torch

from noxl.kernels.rwkv7_chunked import rwkv7_chunked_fwd
from noxl.layers.rwkv7 import RWKV7Layer


def _layer(chunk_size=32):
    torch.manual_seed(0)
    return RWKV7Layer(32, 2, 8, chunk_size=chunk_size)


def _naive(layer, x):
    states = layer.init_state(x.shape[0], x.device)
    outs = []
    for t in range(x.shape[1]):
        y, states = layer.step(x[:, t : t + 1], states)
        outs.append(y)
    return torch.cat(outs, dim=1)


@pytest.mark.parametrize("chunk_size,t_len", [(4, 12), (7, 20), (8, 8), (16, 6)])
def test_chunked_matches_naive(chunk_size, t_len):
    layer = _layer(chunk_size)
    layer.eval()
    x = torch.randn(2, t_len, 32)
    with torch.no_grad():
        y_chunked = layer(x)
        y_naive = _naive(layer, x)
    torch.testing.assert_close(y_chunked, y_naive, atol=1e-4, rtol=1e-4)


def test_chunked_kernel_state_matches_naive():
    torch.manual_seed(1)
    B, T, H, D, L = 2, 10, 2, 8, 4
    r = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H, D)
    kappa = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    a = torch.sigmoid(torch.randn(B, T, H, D))
    coef = a * kappa
    v = torch.randn(B, T, H, D)
    rep = torch.randn(B, T, H, D)
    w = torch.exp(-torch.rand(B, T, H, D))
    y, s_end = rwkv7_chunked_fwd(r, kappa, coef, v, rep, w, L)
    state = torch.zeros(B, H, D, D)
    reads = []
    for t in range(T):
        wt, kt, ct, vt, rt, pt = w[:, t], kappa[:, t], coef[:, t], v[:, t], r[:, t], rep[:, t]
        decayed = wt.unsqueeze(-2) * state
        pred = (decayed * kt.unsqueeze(2)).sum(dim=-1)
        state = decayed - pred.unsqueeze(-1) * ct.unsqueeze(2)
        state = state + vt.unsqueeze(-1) * pt.unsqueeze(2)
        reads.append((state * rt.unsqueeze(2)).sum(dim=-1))
    torch.testing.assert_close(y, torch.stack(reads, dim=1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_end, state, atol=1e-4, rtol=1e-4)


def test_chunked_causality():
    layer = _layer(6)
    layer.eval()
    x = torch.randn(1, 12, 32)
    suffix = torch.randn(1, 5, 32)
    with torch.no_grad():
        full = layer(torch.cat([x, suffix], dim=1))
        part = layer(x)
    torch.testing.assert_close(part, full[:, :12], atol=1e-5, rtol=1e-5)


def test_chunked_gradients_flow():
    layer = _layer(8)
    x = torch.randn(2, 16, 32, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert x.grad is not None
    assert layer.d_proj.weight.grad is not None
