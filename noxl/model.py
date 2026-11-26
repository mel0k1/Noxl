import torch
import torch.nn.functional as F
from torch import nn

from noxl.block import NoxlBlock
from noxl.config import NoxlConfig
from noxl.norm import RMSNorm


class NoxlModel(nn.Module):
    def __init__(self, cfg: NoxlConfig):
        super().__init__()
        self.config = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [NoxlBlock(cfg, cfg.layer_types[i], i in cfg.moe_layers) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: torch.Tensor):
        x = self.embed(ids)
        aux = x.new_zeros(())
        for block in self.blocks:
            x, block_aux = block(x)
            aux = aux + block_aux
        x = self.final_norm(x)
        return self.lm_head(x), aux

    def lm_loss(self, ids: torch.Tensor, targets: torch.Tensor):
        logits, aux = self.forward(ids)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return ce + self.config.aux_loss_weight * aux, logits
