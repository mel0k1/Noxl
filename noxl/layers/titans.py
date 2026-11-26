import math

import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


class TitansLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.u_proj = nn.Linear(d_model, d_head, bias=False)
        self.eta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.theta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.eta_proj.bias, math.log(math.expm1(0.01)))
        nn.init.constant_(self.theta_proj.bias, -2.0)
        self.mu_logit = nn.Parameter(torch.full((n_heads,), 2.2))
        self.out_proj = nn.Linear(d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, D)
        eta = F.softplus(self.eta_proj(x))
        theta = torch.sigmoid(self.theta_proj(x))
        mu = torch.sigmoid(self.mu_logit)
        u = torch.sigmoid(self.u_proj(x).view(B, T, H, D))
        mem = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        mom = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            mem, mom, y_t = self._update(
                mem, mom, q[:, t], k[:, t], v[:, t], eta[:, t], theta[:, t], mu
            )
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1) * u
        return self.out_proj(y.reshape(B, T, H * D))

    def _update(self, mem, mom, q_t, k_t, v_t, eta_t, theta_t, mu):
        pred = (mem * k_t.unsqueeze(2)).sum(dim=-1)
        grad = (v_t - pred).unsqueeze(-1) * k_t.unsqueeze(2)
        mom = mu.unsqueeze(-1).unsqueeze(-1) * mom + eta_t.unsqueeze(-1).unsqueeze(-1) * grad
        mem = (1 - theta_t).unsqueeze(-1).unsqueeze(-1) * mem + mom
        y_t = (mem * q_t.unsqueeze(2)).sum(dim=-1)
        return mem, mom, y_t

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        zeros = torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device)
        return {"mem": zeros.clone(), "mom": zeros.clone()}

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, H, D), dim=-1)
        v = self.v_proj(x).view(B, H, D)
        eta = F.softplus(self.eta_proj(x))
        theta = torch.sigmoid(self.theta_proj(x))
        mu = torch.sigmoid(self.mu_logit)
        u = torch.sigmoid(self.u_proj(x).view(B, H, D))
        if use_triton(x, D):
            from noxl.kernels.recurrent import titans_step

            state["mem"], state["mom"], y = titans_step(
                q, k, v, eta.squeeze(1), theta.squeeze(1), mu.expand(B, H),
                state["mem"], state["mom"],
            )
        else:
            state["mem"], state["mom"], y = self._update(
                state["mem"], state["mom"], q, k, v, eta.squeeze(1), theta.squeeze(1), mu
            )
        y = y * u
        return self.out_proj(y.reshape(B, 1, H * D)), state
