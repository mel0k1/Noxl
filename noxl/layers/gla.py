import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


class GatedLinearAttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.w_proj = nn.Linear(d_model, d_head, bias=True)
        self.gate_proj = nn.Linear(d_model, d_head, bias=True)
        nn.init.constant_(self.w_proj.bias, -3.0)
        nn.init.constant_(self.gate_proj.bias, 0.0)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)
        self.register_buffer(
            "causal", torch.ones(chunk_size, chunk_size, dtype=torch.bool).tril(), persistent=False
        )

    def _decay(self, x: torch.Tensor) -> torch.Tensor:
        return -F.softplus(self.w_proj(x)).clamp(max=15.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, D)
        g = torch.sigmoid(self.gate_proj(x)).view(B, T, H, D)
        lw = self._decay(x).view(B, T, H, D)
        L = self.chunk_size
        n_chunks = (T + L - 1) // L
        pad = n_chunks * L - T
        if pad:
            q, k, v, g, lw = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g, lw))
        q = q.view(B, n_chunks, L, H, D)
        k = k.view(B, n_chunks, L, H, D)
        v = v.view(B, n_chunks, L, H, D)
        g = g.view(B, n_chunks, L, H, D)
        lw = lw.view(B, n_chunks, L, H, D)
        state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        outs = []
        for m in range(n_chunks):
            qm = q[:, m].transpose(1, 2)
            km = k[:, m].transpose(1, 2)
            vm = v[:, m].transpose(1, 2)
            la = lw[:, m].transpose(1, 2).cumsum(dim=2)
            la_last = la[:, :, -1]
            diff = la.unsqueeze(3) - la.unsqueeze(2)
            pair = diff.masked_fill(~self.causal.unsqueeze(-1), float("-inf")).exp()
            attn = torch.einsum("bhid,bhjd,bhijd->bhij", qm, km, pair)
            y_intra = attn @ vm
            y_inter = torch.einsum("bhin,bhnd->bhid", qm * la.exp(), state)
            state = la_last.exp().unsqueeze(-1) * state + torch.einsum(
                "bhin,bhid->bhnd", km * (la_last.unsqueeze(2) - la).exp(), vm
            )
            outs.append((y_intra + y_inter).transpose(1, 2))
        y = torch.cat(outs, dim=1)[:, :T]
        g = g.reshape(B, n_chunks * L, H, D)[:, :T]
        y = y * g
        return self.out_proj(y.reshape(B, T, H * D))

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        shape = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        return {"mem": torch.zeros(shape, device=device)}

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, H, D), dim=-1)
        v = self.v_proj(x).view(B, H, D)
        g = torch.sigmoid(self.gate_proj(x)).view(B, H, D)
        lw = self._decay(x).view(B, H, D)
        if use_triton(x, D):
            from noxl.kernels.recurrent import gla_step

            y, state["mem"] = gla_step(q, k, v, lw.exp(), state["mem"])
        else:
            mem = state["mem"]
            mem = lw.exp().unsqueeze(-1) * mem + k.unsqueeze(-1) * v.unsqueeze(2)
            y = (q.unsqueeze(-1) * mem).sum(dim=-2)
            state["mem"] = mem
        y = y * g
        return self.out_proj(y.reshape(B, 1, H * D)), state
