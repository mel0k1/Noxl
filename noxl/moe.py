import torch
import torch.nn.functional as F
from torch import nn

from noxl.layers.ff import SwiGLU


class MoEFeedForward(nn.Module):
    def __init__(
        self, d_model: int, hidden_dim: int, n_experts: int, top_k: int, n_shared_experts: int
    ):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden_dim) for _ in range(n_experts)])
        self.shared = nn.ModuleList([SwiGLU(d_model, hidden_dim) for _ in range(n_shared_experts)])

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        flat = x.reshape(B * T, D)
        probs = torch.softmax(self.router(flat), dim=-1)
        weights, indices = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(flat)
        for slot in range(self.top_k):
            chosen = indices[:, slot]
            weight = weights[:, slot]
            for expert_id, expert in enumerate(self.experts):
                sel = chosen == expert_id
                if sel.any():
                    out[sel] += weight[sel, None] * expert(flat[sel])
        for shared in self.shared:
            out = out + shared(flat)
        aux = self._load_balance_loss(probs, indices)
        return out.view(B, T, D), aux

    def _load_balance_loss(self, probs: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        one_hot = F.one_hot(indices, self.n_experts).float()
        usage = (one_hot.sum(dim=1) > 0).float().mean(dim=0)
        affinity = probs.mean(dim=0)
        return self.n_experts * (usage * affinity).sum()
