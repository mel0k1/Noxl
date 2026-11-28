import pytest
import torch

import noxl.kernels
from noxl.kernels import TRITON_AVAILABLE
from noxl.layers.deltanet import GatedDeltaNetLayer
from noxl.layers.deltanet2 import GatedDeltaNet2Layer
from noxl.layers.gla import GatedLinearAttentionLayer
from noxl.layers.kda import KimiDeltaAttentionLayer
from noxl.layers.ssd import SSDLayer
from noxl.layers.titans import TitansLayer

pytestmark = pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(), reason="triton kernels need cuda"
)


def _compare_layer(layer, x, steps, monkeypatch, tol=1e-4):
    states = [layer.init_state(x.shape[0], x.device)]
    ref_outputs = []
    for _ in range(steps):
        y, st = layer.step(x, states[-1])
        ref_outputs.append(y)
        states.append({k: v.clone() for k, v in st.items()})
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    tr_states = [layer.init_state(x.shape[0], x.device)]
    tr_outputs = []
    for _ in range(steps):
        y, st = layer.step(x, tr_states[-1])
        tr_outputs.append(y)
        tr_states.append({k: v.clone() for k, v in st.items()})
    for ref, tr in zip(ref_outputs, tr_outputs):
        torch.testing.assert_close(tr, ref, atol=tol, rtol=tol)
    for ref, tr in zip(states[-1].values(), tr_states[-1].values()):
        torch.testing.assert_close(tr, ref, atol=tol, rtol=tol)


def test_ssd_chunked_matches_reference(monkeypatch):
    torch.manual_seed(0)
    layer = SSDLayer(32, 2, 8, 8, 1, 8)
    x = torch.randn(2, 20, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


def test_ssd_chunked_last_chunk_partial(monkeypatch):
    torch.manual_seed(1)
    layer = SSDLayer(32, 2, 8, 16, 2, 8)
    x = torch.randn(1, 13, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


def test_delta_seq_matches_loop(monkeypatch):
    torch.manual_seed(2)
    layer = GatedDeltaNetLayer(32, 2, 8)
    x = torch.randn(2, 16, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


def test_recurrent_step_ssd(monkeypatch):
    torch.manual_seed(3)
    layer = SSDLayer(32, 2, 8, 16, 2, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_recurrent_step_deltanet(monkeypatch):
    torch.manual_seed(4)
    layer = GatedDeltaNetLayer(32, 2, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_recurrent_step_gla(monkeypatch):
    torch.manual_seed(5)
    layer = GatedLinearAttentionLayer(32, 2, 8, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_recurrent_step_mlstm(monkeypatch):
    from noxl.layers.mlstm import MLSTMLayer

    torch.manual_seed(7)
    layer = MLSTMLayer(32, 2, 8, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_recurrent_step_retnet(monkeypatch):
    from noxl.layers.retnet import RetNetLayer

    torch.manual_seed(8)
    layer = RetNetLayer(32, 2, 8, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_kda_seq_matches_loop(monkeypatch):
    torch.manual_seed(9)
    layer = KimiDeltaAttentionLayer(32, 2, 8)
    x = torch.randn(2, 16, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


def test_gd2_chunked_matches_loop(monkeypatch):
    torch.manual_seed(10)
    layer = GatedDeltaNet2Layer(32, 2, 8, chunk_size=8)
    x = torch.randn(2, 20, 32)
    y_ref = layer(x)
    monkeypatch.setattr(noxl.kernels, "FORCE_TRITON", True)
    y_triton = layer(x)
    torch.testing.assert_close(y_triton, y_ref, atol=1e-4, rtol=1e-4)


def test_recurrent_step_kda(monkeypatch):
    torch.manual_seed(11)
    layer = KimiDeltaAttentionLayer(32, 2, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)


def test_recurrent_step_titans(monkeypatch):
    torch.manual_seed(6)
    layer = TitansLayer(32, 2, 8)
    x = torch.randn(3, 1, 32)
    _compare_layer(layer, x, 4, monkeypatch)
