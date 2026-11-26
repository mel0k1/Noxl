import math

import torch
import torch.nn.functional as F
from torch import nn


class _Sin(nn.Module):
    def __init__(self, dim: int, w: float = 10.0):
        super().__init__()
        self.freq = nn.Parameter(w * torch.ones(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.freq * x)


class HyenaLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, window: int = 128):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.d_model = d_model
        self.window = window
        d_head = n_heads * head_dim
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.gate_proj = nn.Linear(d_model, d_head, bias=True)
        self.ogate_proj = nn.Linear(d_model, d_head, bias=True)
        self.short_conv = nn.Conv1d(
            3 * d_head, 3 * d_head, kernel_size=3, groups=3 * d_head, bias=False
        )
        bands = 8
        emb_dim = 2 * bands + 1
        t = torch.linspace(0, 1, window).view(1, window, 1)
        w = 2 * math.pi * torch.arange(window, dtype=torch.float) / window
        f = torch.linspace(1e-4, bands - 1, bands).view(1, 1, bands)
        wv = w.view(1, window, 1)
        z = torch.cat([t, torch.cos(f * wv), torch.sin(f * wv)], dim=-1)
        self.register_buffer("pos_emb", z, persistent=False)
        self.register_buffer("pos_t", t, persistent=False)
        self.implicit_filter = nn.Sequential(
            nn.Linear(emb_dim, 32),
            _Sin(32),
            nn.Linear(32, 32),
            _Sin(32),
            nn.Linear(32, 32),
            _Sin(32),
            nn.Linear(32, d_head, bias=False),
        )
        deltas = torch.log(torch.full((d_head,), 1e-2)) / torch.linspace(
            1.5, 0.3, d_head
        )
        self.register_buffer("deltas", deltas.abs(), persistent=False)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)

    def _filter(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        z = self.pos_emb[:, :length].to(device)
        t = self.pos_t[:, :length].to(device)
        h = self.implicit_filter(z)
        return (h * torch.exp(-t * self.deltas.view(1, 1, -1).to(device))).to(dtype)

    def _long_conv(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        B, T, H, D = x.shape
        length = h.shape[1]
        u = x.reshape(B, T, H * D).transpose(1, 2)
        k = h.squeeze(0).transpose(0, 1).flip(-1).unsqueeze(1)
        y = F.conv1d(F.pad(u, (length - 1, 0)), k, groups=H * D)
        return y.transpose(1, 2).reshape(B, T, H, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        v = self.v_proj(x)
        g = self.gate_proj(x)
        og = self.ogate_proj(x)
        stacked = torch.cat([v, g, og], dim=-1).transpose(1, 2)
        stacked = F.pad(stacked, (2, 0))
        stacked = self.short_conv(stacked)[..., :T].transpose(1, 2)
        v, g, og = stacked.split(H * D, dim=-1)
        v = v.view(B, T, H, D)
        g = g.view(B, T, H, D)
        og = og.view(B, T, H, D)
        h = self._filter(min(T, self.window), x.device, x.dtype)
        y = self._long_conv(v * g, h) * og
        return self.out_proj(F.gelu(y).reshape(B, T, H * D))

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        return {"x": torch.zeros(batch_size, 0, self.d_model, device=device)}

    def step(self, x: torch.Tensor, state: dict):
        x = x[:, -self.window :]
        buf = torch.cat([state["x"], x], dim=1)[:, -self.window :]
        state["x"] = buf
        y = self.forward(buf)
        return y[:, -1:], state
