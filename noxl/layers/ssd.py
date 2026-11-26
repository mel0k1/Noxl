import math

import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


class HeadNorm(nn.Module):
    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


class SSDLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        d_state: int,
        n_groups: int,
        chunk_size: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.d_state = d_state
        self.n_groups = min(n_groups, n_heads)
        self.chunk_size = chunk_size
        d_inner = n_heads * head_dim
        self.d_inner = d_inner
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(
            d_inner, d_inner, kernel_size=4, groups=d_inner, padding=3, bias=False
        )
        self.b_proj = nn.Linear(d_inner, self.n_groups * d_state, bias=False)
        self.c_proj = nn.Linear(d_inner, self.n_groups * d_state, bias=False)
        self.dt_proj = nn.Linear(d_inner, n_heads, bias=True)
        dt_low, dt_high = 0.001, 0.1
        dt_bias = torch.empty(n_heads).uniform_(
            math.log(math.expm1(dt_low)), math.log(math.expm1(dt_high))
        )
        self.dt_proj.bias = nn.Parameter(dt_bias)
        self.a_log = nn.Parameter(torch.log(torch.empty(n_heads).uniform_(1.0, 16.0)))
        self.d_param = nn.Parameter(torch.ones(n_heads, head_dim))
        self.norm = HeadNorm(head_dim)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, P, N, G = self.n_heads, self.head_dim, self.d_state, self.n_groups
        xz = self.in_proj(x)
        xh, z = xz.chunk(2, dim=-1)
        b = self.b_proj(xh).view(B, T, G, N)
        c = self.c_proj(xh).view(B, T, G, N)
        dt = F.softplus(self.dt_proj(xh))
        xc = self.conv(xh.transpose(1, 2))[..., :T].transpose(1, 2)
        v = F.silu(xc).view(B, T, H, P)
        la = dt * -torch.exp(self.a_log)
        y = self._scan(v, la, b, c)
        y = y + self.d_param * v
        y = self.norm(y)
        y = y.reshape(B, T, self.d_inner) * F.silu(z)
        return self.out_proj(y)

    def _scan(
        self, v: torch.Tensor, la: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        if use_triton(v, self.head_dim, self.d_state, self.chunk_size):
            from noxl.kernels.ssd_chunked import ssd_chunked_fwd

            return ssd_chunked_fwd(v, la, b, c, self.chunk_size)
        B, T, H, P = v.shape
        N, G = self.d_state, self.n_groups
        L = self.chunk_size
        n_chunks = (T + L - 1) // L
        pad = n_chunks * L - T
        if pad:
            la = F.pad(la, (0, 0, 0, pad, 0, 0))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            b = F.pad(b, (0, 0, 0, 0, 0, pad))
            c = F.pad(c, (0, 0, 0, 0, 0, pad))
        la = la.view(B, n_chunks, L, H)
        la_cum = la.cumsum(dim=2)
        p = la_cum.exp()
        bh = b.repeat_interleave(H // G, dim=2).view(B, n_chunks, L, H, N)
        ch = c.repeat_interleave(H // G, dim=2).view(B, n_chunks, L, H, N)
        vh = v.view(B, n_chunks, L, H, P)
        diff = la_cum.unsqueeze(3) - la_cum.unsqueeze(2)
        causal = torch.ones(L, L, device=v.device, dtype=torch.bool).tril()
        pair = diff.masked_fill(~causal.unsqueeze(-1), float("-inf")).exp()
        cb = torch.einsum("bclhn,bcmhn->bclmh", ch, bh)
        attn = pair * cb
        y_intra = torch.einsum("bclmh,bcmhp->bclhp", attn, vh)
        la_last = la_cum[:, :, -1]
        w_write = (la_last.unsqueeze(2) - la_cum).exp()
        y_inter = []
        state = torch.zeros(B, H, N, P, device=v.device, dtype=v.dtype)
        for m in range(n_chunks):
            y_inter.append(torch.einsum("blh,blhn,bhnp->blhp", p[:, m], ch[:, m], state))
            state = (
                la_last[:, m].exp().unsqueeze(-1).unsqueeze(-1) * state
                + torch.einsum("blh,blhn,blhp->bhnp", w_write[:, m], bh[:, m], vh[:, m])
            )
        y_inter = torch.stack(y_inter, dim=1)
        return (y_intra + y_inter).reshape(B, n_chunks * L, H, P)[:, :T]

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        return {
            "conv": torch.zeros(batch_size, 3, self.d_inner, device=device),
            "ssm": torch.zeros(
                (batch_size, self.n_heads, self.d_state, self.head_dim), device=device
            ),
        }

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, P, N, G = self.n_heads, self.head_dim, self.d_state, self.n_groups
        xz = self.in_proj(x)
        xh, z = xz.chunk(2, dim=-1)
        b = self.b_proj(xh).view(B, G, N)
        c = self.c_proj(xh).view(B, G, N)
        dt = F.softplus(self.dt_proj(xh))
        window = torch.cat([state["conv"], xh], dim=1)
        weights = self.conv.weight[:, 0]
        xc = (window * weights.transpose(0, 1).unsqueeze(0)).sum(dim=1)
        state["conv"] = window[:, 1:]
        v = F.silu(xc).view(B, H, P)
        a = (dt * -torch.exp(self.a_log)).exp().reshape(B, H)
        bh = b.repeat_interleave(H // G, dim=1)
        ch = c.repeat_interleave(H // G, dim=1)
        ssm = state["ssm"]
        if use_triton(x, self.d_state, self.head_dim):
            from noxl.kernels.recurrent import ssd_step

            ssm, y = ssd_step(v, bh, ch, a, ssm)
        else:
            ssm = a.unsqueeze(-1).unsqueeze(-1) * ssm + bh.unsqueeze(-1) * v.unsqueeze(-2)
            y = (ch.unsqueeze(-1) * ssm).sum(dim=-2)
        y = y + self.d_param * v
        y = self.norm(y)
        state["ssm"] = ssm
        out = y.reshape(B, 1, self.d_inner) * F.silu(z)
        return self.out_proj(out), state
