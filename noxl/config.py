from dataclasses import dataclass, field

MIXER_TYPES = (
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
)

DEFAULT_SCHEDULE = ["ssd", "deltanet", "ssd", "gd2", "ssd", "titans"]

GATE_MODES = ("decoupled", "shared", "erase", "write", "none")


@dataclass
class NoxlConfig:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 12
    layer_types: list[str] = field(default_factory=lambda: list(DEFAULT_SCHEDULE))
    n_heads: int = 8
    head_dim: int = 64
    d_state: int = 64
    n_groups: int = 4
    ffn_mult: float = 3.0
    moe_layers: list[int] | None = None
    n_experts: int = 8
    top_k: int = 2
    n_shared_experts: int = 1
    aux_loss_weight: float = 0.01
    tie_embeddings: bool = True
    chunk_size: int = 64
    gd2_gate_mode: str = "decoupled"

    def __post_init__(self):
        if len(self.layer_types) != self.n_layers:
            self.layer_types = [
                self.layer_types[i % len(self.layer_types)] for i in range(self.n_layers)
            ]
        for layer_type in self.layer_types:
            if layer_type not in MIXER_TYPES:
                raise ValueError(f"unknown mixer type: {layer_type}")
        if self.gd2_gate_mode not in GATE_MODES:
            raise ValueError(f"unknown gate mode: {self.gd2_gate_mode}")
        if self.moe_layers is None:
            self.moe_layers = list(range(1, self.n_layers, 2))
        self.moe_layers = [i for i in self.moe_layers if 0 <= i < self.n_layers]
        if self.top_k > self.n_experts:
            raise ValueError("top_k cannot exceed n_experts")
        if self.n_heads * self.head_dim < self.d_model:
            raise ValueError("n_heads * head_dim must cover d_model for qkv mixers")
