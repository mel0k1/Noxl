import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


class MLSTMLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, chunk_size: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.f_proj = nn.Linear(d_model, n_heads, bias=True)
        self.i_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_head, bias=True)
        nn.init.constant_(self.f_proj.bias, 3.0)
        nn.init.constant_(self.i_proj.bias, 0.0)
        nn.init.constant_(self.o_proj.bias, 0.0)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)
        self.register_buffer(
            "causal", torch.ones(chunk_size, chunk_size, dtype=torch.bool).tril(), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D)
        k = self.k_proj(x).view(B, T, H, D)
        v = self.v_proj(x).view(B, T, H, D)
        o = torch.sigmoid(self.o_proj(x)).view(B, T, H, D)
        lf = F.logsigmoid(self.f_proj(x))
        li = F.logsigmoid(self.i_proj(x))
        L = self.chunk_size
        n_chunks = (T + L - 1) // L
        pad = n_chunks * L - T
        if pad:
            q, k, v, o = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, o))
            lf, li = (F.pad(t, (0, 0, 0, pad)) for t in (lf, li))
        q = q.view(B, n_chunks, L, H, D)
        k = k.view(B, n_chunks, L, H, D)
        v = v.view(B, n_chunks, L, H, D)
        o = o.view(B, n_chunks, L, H, D)
        lf = lf.view(B, n_chunks, L, H)
        li = li.view(B, n_chunks, L, H)
        state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
        num = torch.zeros(B, H, D, device=x.device, dtype=x.dtype)
        outs = []
        for m in range(n_chunks):
            qm = q[:, m].transpose(1, 2)
            km = k[:, m].transpose(1, 2)
            vm = v[:, m].transpose(1, 2)
            om = o[:, m].transpose(1, 2)
            lfm = lf[:, m].transpose(1, 2)
            lim = li[:, m].transpose(1, 2)
            Lf = lfm.cumsum(dim=2)
            Lf_last = Lf[:, :, -1]
            pair = (
                (Lf.unsqueeze(3) - Lf.unsqueeze(2) + lim.unsqueeze(2))
                .masked_fill(~self.causal, float("-inf"))
                .exp()
            )
            qk = torch.einsum("bhtd,bhsd->bhts", qm, km)
            y_intra = torch.einsum("bhts,bhsd->bhtd", qk * pair, vm)
            n_intra = torch.einsum("bhts,bhsd->bhtd", pair, km)
            p_decay = Lf.exp()
            y_inter = torch.einsum("bhde,bhte->bhtd", state, qm) * p_decay.unsqueeze(-1)
            n_t = n_intra + p_decay.unsqueeze(-1) * num.unsqueeze(2)
            denom = (n_t * qm).sum(dim=-1).abs().clamp(min=1.0)
            h = om * (y_intra + y_inter) / denom.unsqueeze(-1)
            outs.append(h.transpose(1, 2))
            w = (Lf_last.unsqueeze(2) - Lf + lim).exp()
            carry = Lf_last.exp()
            state = carry.unsqueeze(-1).unsqueeze(-1) * state + torch.einsum(
                "bhl,bhld,bhle->bhde", w, vm, km
            )
            num = carry.unsqueeze(-1) * num + torch.einsum("bhl,bhld->bhd", w, km)
        y = torch.cat(outs, dim=1)[:, :T]
        return self.out_proj(y.reshape(B, T, H * D))

    def _update(self, mem, num, q_t, k_t, v_t, f_t, i_t):
        mem = f_t.unsqueeze(-1).unsqueeze(-1) * mem
        mem = mem + i_t.unsqueeze(-1).unsqueeze(-1) * v_t.unsqueeze(-1) * k_t.unsqueeze(2)
        num = f_t.unsqueeze(-1) * num + i_t.unsqueeze(-1) * k_t
        y = (mem * q_t.unsqueeze(2)).sum(dim=-1)
        return mem, num, y

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        zeros = torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device)
        return {
            "mem": zeros.clone(),
            "num": torch.zeros(batch_size, self.n_heads, self.head_dim, device=device),
        }

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, H, D)
        k = self.k_proj(x).view(B, H, D)
        v = self.v_proj(x).view(B, H, D)
        o = torch.sigmoid(self.o_proj(x)).view(B, H, D)
        f = torch.sigmoid(self.f_proj(x)).view(B, H)
        i = torch.sigmoid(self.i_proj(x)).view(B, H)
        if use_triton(x, D):
            from noxl.kernels.recurrent import mlstm_step

            state["mem"], state["num"], y = mlstm_step(q, k, v, f, i, state["mem"], state["num"])
        else:
            state["mem"], state["num"], y = self._update(
                state["mem"], state["num"], q, k, v, f, i
            )
        denom = (state["num"] * q).sum(dim=-1).abs().clamp(min=1.0)
        h = o * y / denom.unsqueeze(-1)
        return self.out_proj(h.reshape(B, 1, H * D)), state
