from torch import nn

from noxl.config import NoxlConfig
from noxl.layers import (
    GatedDeltaNet2Layer,
    GatedDeltaNetLayer,
    GatedLinearAttentionLayer,
    HyenaLayer,
    KimiDeltaAttentionLayer,
    Mamba3Layer,
    MLSTMLayer,
    RetNetLayer,
    RWKV7Layer,
    SSDLayer,
    TestTimeTrainingLayer,
    TitansLayer,
)
from noxl.layers.ff import SwiGLU
from noxl.moe import MoEFeedForward
from noxl.norm import RMSNorm


def build_mixer(cfg: NoxlConfig, layer_type: str) -> nn.Module:
    if layer_type == "ssd":
        return SSDLayer(
            cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.n_groups, cfg.chunk_size
        )
    if layer_type == "ssd3":
        return Mamba3Layer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.d_state, cfg.chunk_size)
    if layer_type == "kda":
        return KimiDeltaAttentionLayer(cfg.d_model, cfg.n_heads, cfg.head_dim)
    if layer_type == "rwkv7":
        return RWKV7Layer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk_size)
    if layer_type == "ttt":
        return TestTimeTrainingLayer(cfg.d_model, cfg.n_heads, cfg.head_dim)
    if layer_type == "deltanet":
        return GatedDeltaNetLayer(cfg.d_model, cfg.n_heads, cfg.head_dim)
    if layer_type == "gd2":
        return GatedDeltaNet2Layer(
            cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk_size, cfg.gd2_gate_mode
        )
    if layer_type == "gla":
        return GatedLinearAttentionLayer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk_size)
    if layer_type == "mlstm":
        return MLSTMLayer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk_size)
    if layer_type == "retnet":
        return RetNetLayer(cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.chunk_size)
    if layer_type == "hyena":
        return HyenaLayer(cfg.d_model, cfg.n_heads, cfg.head_dim)
    if layer_type == "titans":
        return TitansLayer(cfg.d_model, cfg.n_heads, cfg.head_dim)
    raise ValueError(f"unknown mixer type: {layer_type}")


class NoxlBlock(nn.Module):
    def __init__(self, cfg: NoxlConfig, layer_type: str, use_moe: bool):
        super().__init__()
        self.use_moe = use_moe
        self.mixer_norm = RMSNorm(cfg.d_model)
        self.mixer = build_mixer(cfg, layer_type)
        self.ffn_norm = RMSNorm(cfg.d_model)
        hidden = max(64, int(cfg.d_model * cfg.ffn_mult))
        if use_moe:
            self.ffn = MoEFeedForward(
                cfg.d_model, hidden, cfg.n_experts, cfg.top_k, cfg.n_shared_experts
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, hidden)

    def forward(self, x):
        x = x + self.mixer(self.mixer_norm(x))
        h = self.ffn_norm(x)
        if self.use_moe:
            f, aux = self.ffn(h)
            return x + f, aux
        return x + self.ffn(h), x.new_zeros(())

    def step(self, x, state):
        y, state = self.mixer.step(self.mixer_norm(x), state)
        x = x + y
        h = self.ffn_norm(x)
        if self.use_moe:
            f, _ = self.ffn(h)
        else:
            f = self.ffn(h)
        return x + f, state
