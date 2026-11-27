import pytest
import torch

from noxl.block import build_mixer
from noxl.config import NoxlConfig
from noxl.model import NoxlModel

D_MODEL = 32
N_HEADS = 2
HEAD_DIM = 16
SEQ = 48
CUT = 24


def build(layer_type):
    cfg = NoxlConfig(
        vocab_size=64,
        d_model=D_MODEL,
        n_layers=1,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        d_state=16,
        n_groups=2,
        chunk_size=16,
    )
    return build_mixer(cfg, layer_type)


@pytest.mark.parametrize(
    "layer_type",
    [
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
    ],

)
def test_layer_causality(layer_type):
    torch.manual_seed(0)
    layer = build(layer_type)
    layer.eval()
    x = torch.randn(2, SEQ, D_MODEL)
    with torch.no_grad():
        base = layer(x)
        perturbed_x = x.clone()
        perturbed_x[:, CUT:] = perturbed_x[:, CUT:] * -1
        perturbed = layer(perturbed_x)
    prefix_diff = (base[:, :CUT] - perturbed[:, :CUT]).abs().max()
    assert prefix_diff.item() == 0.0


def test_model_causality():
    torch.manual_seed(1)
    cfg = NoxlConfig(
        vocab_size=64,
        d_model=32,
        n_layers=4,
        layer_types=["ssd", "deltanet", "gla", "titans"],
        n_heads=2,
        head_dim=16,
        d_state=16,
        n_groups=2,
        moe_layers=[1, 3],
        n_experts=4,
        chunk_size=16,
    )
    model = NoxlModel(cfg)
    model.eval()
    ids = torch.randint(0, 64, (2, SEQ))
    with torch.no_grad():
        base_logits, _ = model(ids)
        perturbed_ids = ids.clone()
        perturbed_ids[:, CUT:] = (perturbed_ids[:, CUT:] + 7) % 64
        perturbed_logits, _ = model(perturbed_ids)
    prefix_diff = (base_logits[:, :CUT] - perturbed_logits[:, :CUT]).abs().max()
    assert prefix_diff.item() == 0.0
