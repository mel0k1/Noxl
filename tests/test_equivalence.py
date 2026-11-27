import pytest
import torch

from noxl.block import build_mixer
from noxl.config import NoxlConfig

D_MODEL = 32
N_HEADS = 2
HEAD_DIM = 16
SEQ = 40
CHUNK = 16

MIXER_TYPES = [
    "ssd",
    "ssd3",
    "deltanet",
    "gd2",
    "kda",
    "gla",
    "mlstm",
    "retnet",
    "hyena",
    "rwkv7",
    "ttt",
    "titans",
]


def build(layer_type):
    cfg = NoxlConfig(
        vocab_size=64,
        d_model=D_MODEL,
        n_layers=1,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        d_state=16,
        n_groups=2,
        chunk_size=CHUNK,
    )
    return build_mixer(cfg, layer_type)


@pytest.mark.parametrize("layer_type", MIXER_TYPES)
def test_streaming_matches_parallel(layer_type):
    torch.manual_seed(0)
    layer = build(layer_type)
    layer.eval()
    x = torch.randn(2, SEQ, D_MODEL)
    with torch.no_grad():
        parallel = layer(x)
        state = layer.init_state(2, x.device)
        streamed = []
        for t in range(SEQ):
            out, state = layer.step(x[:, t : t + 1], state)
            streamed.append(out)
        streamed = torch.cat(streamed, dim=1)
    assert torch.allclose(parallel, streamed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("layer_type", MIXER_TYPES)
def test_chunked_resume_matches_full(layer_type):
    torch.manual_seed(2)
    layer = build(layer_type)
    layer.eval()
    x = torch.randn(2, SEQ, D_MODEL)
    with torch.no_grad():
        full = layer(x)
        state = layer.init_state(2, x.device)
        segments = []
        for t in range(SEQ):
            out, state = layer.step(x[:, t : t + 1], state)
            segments.append(out)
        resumed = torch.cat(segments, dim=1)
    assert torch.allclose(full, resumed, atol=1e-4, rtol=1e-4)
