import math

import torch
import torch.nn.functional as F
from torch import nn

from noxl.norm import RMSNorm


class Mamba3Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        d_state: int,
        chunk_size: int,
        mimo_rank: int = 4,
    ):
        super().__init__()
        if d_state % 2 != 0:
            raise ValueError("d_state must be even for the complex state")
        rank = min(mimo_rank, head_dim)
        while head_dim % rank != 0:
            rank -= 1
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.d_state = d_state
        self.rank = rank
        self.part = head_dim // rank
        self.n_pairs = d_state // 2
        self.d_inner = n_heads * head_dim
        d_inner = self.d_inner
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(
            d_inner, d_inner, kernel_size=4, groups=d_inner, padding=3, bias=False
        )
        self.x_mimo_proj = nn.Linear(d_inner, d_inner, bias=False)
        hp = n_heads * self.n_pairs
        self.b_proj = nn.Linear(d_inner, 2 * hp * rank, bias=False)
        self.c_proj = nn.Linear(d_inner, 2 * hp * rank, bias=False)
        self.dt_proj = nn.Linear(d_inner, n_heads, bias=True)
        self.theta_proj = nn.Linear(d_inner, hp, bias=True)
        self.lam_proj = nn.Linear(d_inner, n_heads, bias=True)
        dt_low, dt_high = 0.001, 0.1
        dt_bias = torch.empty(n_heads).uniform_(
            math.log(math.expm1(dt_low)), math.log(math.expm1(dt_high))
        )
        self.dt_proj.bias = nn.Parameter(dt_bias)
        nn.init.zeros_(self.lam_proj.bias)
        self.a_log = nn.Parameter(torch.log(torch.empty(n_heads).uniform_(1.0, 16.0)))
        self.d_param = nn.Parameter(torch.ones(n_heads, head_dim))
        self.norm = RMSNorm(head_dim)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def _inputs(self, x: torch.Tensor, conv_window: torch.Tensor | None):
        B, T, _ = x.shape
        H, N, R, P = self.n_heads, self.n_pairs, self.rank, self.part
        xz = self.in_proj(x)
        xh, z = xz.chunk(2, dim=-1)
        if conv_window is None:
            xc = self.conv(xh.transpose(1, 2))[..., :T].transpose(1, 2)
        else:
            window = torch.cat([conv_window, xh], dim=1)
            weights = self.conv.weight[:, 0].transpose(0, 1)
            xc = (window * weights.unsqueeze(0)).sum(dim=1).unsqueeze(1)
        v = F.silu(xc)
        xm = self.x_mimo_proj(xh).view(B, T, H, P, R)
        b = self.b_proj(xh).view(B, T, H, N, 2, R)
        c = self.c_proj(xh).view(B, T, H, N, 2, R)
        dt = F.softplus(self.dt_proj(xh))
        theta = F.softplus(self.theta_proj(xh).view(B, T, H, N))
        lam = torch.sigmoid(self.lam_proj(xh))
        return xh, z, v, xm, b, c, dt, theta, lam

    def _update(self, h, v_prev, b_t, x_t, dt_t, theta_t, lam_t):
        alpha = torch.exp(-dt_t * torch.exp(self.a_log))
        ang = (dt_t.unsqueeze(-1) * theta_t).unsqueeze(-1)
        cos, sin = torch.cos(ang), torch.sin(ang)

        def rotate(s):
            re = s[..., 0, :]
            im = s[..., 1, :]
            return torch.stack([cos * re - sin * im, sin * re + cos * im], dim=-2)

        alpha = alpha.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        h = alpha * rotate(h)
        v_rot = alpha * rotate(v_prev)
        v_t = torch.einsum("bhnir,bhpr->bhnip", b_t, x_t)
        scale = ((1.0 - lam_t) * dt_t).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        gain = (lam_t * dt_t).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        h = h + scale * v_rot + gain * v_t
        return h, v_t

    def _read(self, h, c_t):
        y = torch.einsum("bhnr,bhnp->bhpr", c_t[..., 0, :], h[..., 0, :]) - torch.einsum(
            "bhnr,bhnp->bhpr", c_t[..., 1, :], h[..., 1, :]
        )
        return y

    def _finish(self, y, v, z):
        B, T = y.shape[:2]
        y = y.reshape(B, T, self.d_inner)
        y = y.view(B, T, self.n_heads, self.head_dim) + self.d_param * v.view(
            B, T, self.n_heads, self.head_dim
        )
        y = self.norm(y)
        y = y.reshape(B, T, self.d_inner) * F.silu(z)
        return self.out_proj(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, N, P = self.n_heads, self.n_pairs, self.part
        xh, z, v, xm, b, c, dt, theta, lam = self._inputs(x, None)
        h = torch.zeros(B, H, N, 2, P, device=x.device, dtype=x.dtype)
        v_prev = torch.zeros(B, H, N, 2, P, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            h, v_prev = self._update(
                h, v_prev, b[:, t], xm[:, t], dt[:, t], theta[:, t], lam[:, t]
            )
            outputs.append(self._read(h, c[:, t]))
        y = torch.stack(outputs, dim=1)
        return self._finish(y, v, z)

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        return {
            "conv": torch.zeros(batch_size, 3, self.d_inner, device=device),
            "h": torch.zeros(
                batch_size, self.n_heads, self.n_pairs, 2, self.part, device=device
            ),
            "v_prev": torch.zeros(
                batch_size, self.n_heads, self.n_pairs, 2, self.part, device=device
            ),
        }

    def step(self, x: torch.Tensor, state: dict):
        xh, z, v, xm, b, c, dt, theta, lam = self._inputs(x, state["conv"])
        state["conv"] = torch.cat([state["conv"], xh], dim=1)[:, 1:]
        h, v_prev = self._update(
            state["h"], state["v_prev"], b[:, 0], xm[:, 0], dt[:, 0], theta[:, 0], lam[:, 0]
        )
        y = self._read(h, c[:, 0])
        state["h"] = h
        state["v_prev"] = v_prev
        out = self._finish(y.unsqueeze(1), v[:, :1], z[:, :1])
        return out, state
