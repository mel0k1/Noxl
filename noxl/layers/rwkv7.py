import math

import torch
from torch import nn

from noxl.kernels.rwkv7_chunked import rwkv7_chunked_fwd
from noxl.norm import RMSNorm


class RWKV7Layer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        d_head = n_heads * head_dim
        self.mu_r = nn.Parameter(torch.zeros(d_model))
        self.mu_k = nn.Parameter(torch.zeros(d_model))
        self.mu_v = nn.Parameter(torch.zeros(d_model))
        self.mu_g = nn.Parameter(torch.zeros(d_model))
        self.r_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.a_proj = nn.Linear(d_model, d_head, bias=True)
        self.d_proj = nn.Linear(d_model, d_head, bias=True)
        self.g_proj = nn.Linear(d_model, d_head, bias=True)
        nn.init.constant_(self.a_proj.bias, -2.0)
        self.xi = nn.Parameter(torch.ones(head_dim))
        self.replacement = nn.Parameter(torch.full((head_dim,), 0.2))
        self.bonus = nn.Parameter(torch.zeros(head_dim))
        self.head_norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)

    def _shift(self, x: torch.Tensor, mu: torch.Tensor, x_prev: torch.Tensor):
        return x + mu * (x_prev - x)

    def _projections(self, x: torch.Tensor, x_prev: torch.Tensor):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        r = self._shift(x, self.mu_r, x_prev)
        k = self._shift(x, self.mu_k, x_prev)
        v = self._shift(x, self.mu_v, x_prev)
        g = self._shift(x, self.mu_g, x_prev)
        r = self.r_proj(r).view(B, T, H, D)
        k = self.k_proj(k).view(B, T, H, D)
        v = self.v_proj(v).view(B, T, H, D)
        a = torch.sigmoid(self.a_proj(x)).view(B, T, H, D)
        w = torch.exp(-math.exp(-0.5) * torch.sigmoid(torch.tanh(self.d_proj(x)))).view(B, T, H, D)
        g = torch.sigmoid(self.g_proj(g)).view(B, T, H, D)
        return r, k, v, a, w, g

    def _update(self, state, r_t, k_t, v_t, a_t, w_t):
        kappa = k_t * self.xi
        kappa = kappa / kappa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        replacement = k_t * (1.0 + self.replacement * (a_t - 1.0))
        decayed = w_t.unsqueeze(-2) * state
        pred = (decayed * kappa.unsqueeze(2)).sum(dim=-1)
        state = decayed - pred.unsqueeze(-1) * (a_t * kappa).unsqueeze(2)
        state = state + v_t.unsqueeze(-1) * replacement.unsqueeze(2)
        read = (state * r_t.unsqueeze(2)).sum(dim=-1)
        bonus = v_t * (r_t * (self.bonus * replacement)).sum(dim=-1).unsqueeze(-1)
        y_t = self.head_norm(read) + bonus
        return state, y_t

    def _core(self, x: torch.Tensor, x_prev: torch.Tensor):
        r, k, v, a, w, g = self._projections(x, x_prev)
        kappa = k * self.xi
        kappa = kappa / kappa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        coef = a * kappa
        rep = k * (1.0 + self.replacement * (a - 1.0))
        return r, kappa, coef, v, rep, w, g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        r, kappa, coef, v, rep, w, g = self._core(x, prev)
        reads, _ = rwkv7_chunked_fwd(r, kappa, coef, v, rep, w, self.chunk_size)
        bonus = v * (r * (self.bonus * rep)).sum(-1, keepdim=True)
        y = self.head_norm(reads) + bonus
        return self.out_proj((y * g).reshape(B, T, H * D))

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        shape = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        return {
            "mem": torch.zeros(shape, device=device),
            "x_prev": torch.zeros(batch_size, self.d_model, device=device),
        }

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        r, k, v, a, w, g = self._projections(x, state["x_prev"].unsqueeze(1))
        state["mem"], y = self._update(state["mem"], r[:, 0], k[:, 0], v[:, 0], a[:, 0], w[:, 0])
        state["x_prev"] = x[:, 0]
        out = (y * g[:, 0]).reshape(B, 1, H * D)
        return self.out_proj(out), state
