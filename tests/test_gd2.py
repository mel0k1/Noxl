import pytest
import torch
import torch.nn.functional as F

import noxl.kernels
from noxl.config import GATE_MODES
from noxl.layers.deltanet2 import GatedDeltaNet2Layer


def _layer(gate_mode="decoupled"):
    torch.manual_seed(0)
    return GatedDeltaNet2Layer(32, 2, 8, gate_mode=gate_mode)


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="triton kernels need cuda")


def test_forward_step_equivalence():
    layer = _layer()
    layer.eval()
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        y_parallel = layer(x)
        states = layer.init_state(2, x.device)
        streamed = []
        for t in range(24):
            y, states = layer.step(x[:, t : t + 1], states)
            streamed.append(y)
    y_streamed = torch.cat(streamed, dim=1)
    torch.testing.assert_close(y_streamed, y_parallel, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_gd2_seq_kernel_matches_loop(monkeypatch):
    layer = _layer()
    x = torch.randn(2, 16, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


@needs_cuda
def test_gd2_step_kernel_matches_update(monkeypatch):
    layer = _layer()
    x = torch.randn(3, 1, 32)
    with torch.no_grad():
        states = layer.init_state(3, x.device)
        ref_outputs = []
        for _ in range(4):
            y, states = layer.step(x, states)
            ref_outputs.append(y)
        monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
        states = layer.init_state(3, x.device)
        triton_outputs = []
        for _ in range(4):
            y, states = layer.step(x, states)
            triton_outputs.append(y)
    for ref, triton in zip(ref_outputs, triton_outputs):
        torch.testing.assert_close(triton, ref, atol=1e-4, rtol=1e-4)


def test_write_gate_zero_freezes_state():
    H, D = 2, 8
    layer = _layer()
    state = torch.zeros(1, H, D, D)
    q = F.normalize(torch.randn(1, H, D), dim=-1)
    k = F.normalize(torch.randn(1, H, D), dim=-1)
    v = torch.randn(1, H, D)
    alpha = torch.ones(1, H, D)
    erase = torch.ones(1, H, D)
    write = torch.zeros(1, H, D)
    with torch.no_grad():
        for _ in range(3):
            state, y = layer._update(state, q, k, v, alpha, erase, write)
    assert state.abs().max().item() == 0.0
    assert y.abs().max().item() == 0.0


def test_erase_zero_accumulates_writes():
    H, D = 2, 8
    layer = _layer()
    state = torch.zeros(1, H, D, D)
    expected = torch.zeros(1, H, D, D)
    alpha = torch.ones(1, H, D)
    erase = torch.zeros(1, H, D)
    write = torch.ones(1, H, D)
    torch.manual_seed(1)
    with torch.no_grad():
        for _ in range(5):
            q = F.normalize(torch.randn(1, H, D), dim=-1)
            k = F.normalize(torch.randn(1, H, D), dim=-1)
            v = torch.randn(1, H, D)
            state, y = layer._update(state, q, k, v, alpha, erase, write)
            expected = expected + v.unsqueeze(-1) * k.unsqueeze(2)
    torch.testing.assert_close(state, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("gate_mode", GATE_MODES)
def test_forward_step_equivalence_per_gate_mode(gate_mode):
    layer = _layer(gate_mode)
    layer.eval()
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        y_parallel = layer(x)
        states = layer.init_state(2, x.device)
        streamed = []
        for t in range(24):
            y, states = layer.step(x[:, t : t + 1], states)
            streamed.append(y)
    y_streamed = torch.cat(streamed, dim=1)
    torch.testing.assert_close(y_streamed, y_parallel, atol=1e-4, rtol=1e-4)


@needs_cuda
@pytest.mark.parametrize("gate_mode", GATE_MODES)
def test_seq_kernel_matches_loop_per_gate_mode(monkeypatch, gate_mode):
    layer = _layer(gate_mode)
    x = torch.randn(2, 16, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("gate_mode", GATE_MODES)
def test_causality_per_gate_mode(gate_mode):
    layer = _layer(gate_mode)
    layer.eval()
    x = torch.randn(1, 12, 32)
    suffix = torch.randn(1, 6, 32)
    with torch.no_grad():
        full = layer(torch.cat([x, suffix], dim=1))
        part = layer(x)
    torch.testing.assert_close(part, full[:, :12], atol=1e-5, rtol=1e-5)


EXPECTED_EXTRA_PARAMS = {
    "decoupled": 2 * (32 * 16 + 16),
    "shared": 32 * 16 + 16,
    "erase": 32 * 16 + 16,
    "write": 32 * 16 + 16,
    "none": 0,
}


@pytest.mark.parametrize("gate_mode", GATE_MODES)
def test_gate_projection_count(gate_mode):
    layer = _layer(gate_mode)
    base = 4 * (32 * 16) + (32 * 16 + 16) + 16 * 32  # q/k/v/z, decay+bias, out
    n_params = sum(p.numel() for p in layer.parameters())
    assert n_params == base + EXPECTED_EXTRA_PARAMS[gate_mode]


def test_unknown_gate_mode_raises():
    with pytest.raises(ValueError):
        GatedDeltaNet2Layer(32, 2, 8, gate_mode="both")
