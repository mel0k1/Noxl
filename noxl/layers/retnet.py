import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


class RetNetLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.g_proj = nn.Linear(d_model, d_head, bias=False)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)
        decay = torch.log(1.0 - 2.0 ** (-5 - torch.arange(n_heads, dtype=torch.float)))
        self.register_buffer("decay", decay, persistent=False)
        self.register_buffer(
            "causal", torch.ones(chunk_size, chunk_size, dtype=torch.bool).tril(), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D)
        k = (self.k_proj(x) * self.head_dim**-0.5).view(B, T, H, D)
        v = self.v_proj(x).view(B, T, H, D)
        g = self.g_proj(x).view(B, T, H, D)
        L = self.chunk_size
        n_chunks = (T + L - 1) // L
        pad = n_chunks * L - T
        if pad:
            q, k, v, g = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g))
        q = q.view(B, n_chunks, L, H, D)
        k = k.view(B, n_chunks, L, H, D)
        v = v.view(B, n_chunks, L, H, D)
        state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        outs = []
        for m in range(n_chunks):
            qm = q[:, m].transpose(1, 2)
            km = k[:, m].transpose(1, 2)
            vm = v[:, m].transpose(1, 2)
            lm = self.decay.view(1, H, 1).expand(B, H, L).to(x.dtype)
            la_cum = lm.cumsum(dim=2)
            diff = la_cum.unsqueeze(3) - la_cum.unsqueeze(2)
            pair = diff.masked_fill(~self.causal, float("-inf")).exp()
            qk = torch.einsum("bhtd,bhsd->bhts", qm, km)
            y_intra = torch.einsum("bhts,bhsd->bhtd", qk * pair, vm)
            y_inter = torch.einsum("bhtd,bhde->bhte", qm, state) * la_cum.exp().unsqueeze(-1)
            outs.append((y_intra + y_inter).transpose(1, 2))
            la_last = la_cum[:, :, -1]
            w = (la_last.unsqueeze(2) - la_cum).exp()
            state = la_last.exp().unsqueeze(-1).unsqueeze(-1) * state + torch.einsum(
                "bhl,bhld,bhle->bhde", w, km, vm
            )
        y = _rms(torch.cat(outs, dim=1)[:, :T])
        y = y * F.silu(g[:, :T])
        return self.out_proj(y.reshape(B, T, H * D))

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        shape = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        return {"mem": torch.zeros(shape, device=device)}

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, H, D)
        k = (self.k_proj(x) * self.head_dim**-0.5).view(B, H, D)
        v = self.v_proj(x).view(B, H, D)
        g = self.g_proj(x).view(B, 1, H, D)
        if use_triton(x, D):
            from noxl.kernels.recurrent import retnet_step

            y, state["mem"] = retnet_step(q, k, v, self.decay.exp(), state["mem"])
        else:
            mem = state["mem"]
            gamma = self.decay.exp().view(1, H, 1, 1).to(mem.dtype)
            mem = gamma * mem + k.unsqueeze(-1) * v.unsqueeze(2)
            y = (q.unsqueeze(-1) * mem).sum(dim=-2)
            state["mem"] = mem
        y = _rms(y.view(B, 1, H, D))
        y = y * F.silu(g)
        return self.out_proj(y.reshape(B, 1, H * D)), state
