import math

import torch
import torch.nn.functional as F
from torch import nn


def _inner_loss(W, k_t, v_t):
    pred = torch.einsum("bhij,bhj->bhi", W, k_t)
    return 0.5 * ((pred - v_t) ** 2).sum()


class TestTimeTrainingLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.gate_proj = nn.Linear(d_model, d_head, bias=True)
        nn.init.constant_(self.gate_proj.bias, 0.0)
        lr_init = math.log(math.expm1(0.1))
        self.lr = nn.Parameter(torch.full((n_heads,), lr_init))
        self.momentum = nn.Parameter(torch.zeros(n_heads))
        self.weight_decay = nn.Parameter(torch.full((n_heads,), -4.0))
        self.out_proj = nn.Linear(d_head, d_model, bias=False)
        self._grad = torch.func.grad(_inner_loss)

    def _gates(self, x: torch.Tensor):
        return (
            F.softplus(self.lr),
            torch.sigmoid(self.momentum),
            torch.sigmoid(self.weight_decay),
        )

    def _update(self, state, q_t, k_t, v_t, eta_t, mu_t, wd_t):
        grad = self._grad(state["W"], k_t, v_t)
        state["M"] = mu_t.unsqueeze(-1).unsqueeze(-1) * state["M"] + eta_t.unsqueeze(
            -1
        ).unsqueeze(-1) * grad
        state["W"] = (1.0 - wd_t.unsqueeze(-1).unsqueeze(-1)) * state["W"] - state["M"]
        y_t = torch.einsum("bhij,bhj->bhi", state["W"], q_t)
        return state, y_t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D)
        k = self.k_proj(x).view(B, T, H, D)
        v = self.v_proj(x).view(B, T, H, D)
        g = torch.sigmoid(self.gate_proj(x)).view(B, T, H, D)
        eta, mu, wd = self._gates(x)
        state = {
            "W": torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype),
            "M": torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype),
        }
        outputs = []
        for t in range(T):
            state, y_t = self._update(state, q[:, t], k[:, t], v[:, t], eta, mu, wd)
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)
        return self.out_proj((y * g).reshape(B, T, H * D))

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        shape = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        return {
            "W": torch.zeros(shape, device=device),
            "M": torch.zeros(shape, device=device),
        }

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, H, D)
        k = self.k_proj(x).view(B, H, D)
        v = self.v_proj(x).view(B, H, D)
        g = torch.sigmoid(self.gate_proj(x)).view(B, H, D)
        eta, mu, wd = self._gates(x)
        state, y = self._update(state, q, k, v, eta, mu, wd)
        return self.out_proj((y * g).reshape(B, 1, H * D)), state
