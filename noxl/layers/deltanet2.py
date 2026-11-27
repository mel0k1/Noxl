import torch
import torch.nn.functional as F
from torch import nn

from noxl.config import GATE_MODES
from noxl.kernels import use_triton


class GatedDeltaNet2Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        chunk_size: int = 64,
        gate_mode: str = "decoupled",
    ):
        super().__init__()
        if gate_mode not in GATE_MODES:
            raise ValueError(f"unknown gate mode: {gate_mode}")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.gate_mode = gate_mode
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.gate_proj = nn.Linear(d_model, d_head, bias=False)
        if gate_mode in ("decoupled", "erase"):
            self.erase_proj = nn.Linear(d_model, d_head, bias=True)
            nn.init.constant_(self.erase_proj.bias, 2.0)
        if gate_mode in ("decoupled", "write"):
            self.write_proj = nn.Linear(d_model, d_head, bias=True)
            nn.init.constant_(self.write_proj.bias, 2.0)
        if gate_mode == "shared":
            self.ew_proj = nn.Linear(d_model, d_head, bias=True)
            nn.init.constant_(self.ew_proj.bias, 2.0)
        self.decay_proj = nn.Linear(d_model, d_head, bias=True)
        nn.init.constant_(self.decay_proj.bias, -3.0)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)

    def _gates(self, x: torch.Tensor):
        alpha = torch.exp(-F.softplus(self.decay_proj(x)).clamp(max=15.0))
        if self.gate_mode == "decoupled":
            erase = torch.sigmoid(self.erase_proj(x))
            write = torch.sigmoid(self.write_proj(x))
        elif self.gate_mode == "shared":
            erase = torch.sigmoid(self.ew_proj(x))
            write = erase
        elif self.gate_mode == "erase":
            erase = torch.sigmoid(self.erase_proj(x))
            write = torch.ones_like(alpha)
        elif self.gate_mode == "write":
            erase = torch.ones_like(alpha)
            write = torch.sigmoid(self.write_proj(x))
        else:
            erase = torch.ones_like(alpha)
            write = torch.ones_like(alpha)
        return alpha, erase, write

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, D)
        z = self.gate_proj(x).view(B, T, H, D)
        alpha, erase, write = self._gates(x)
        alpha = alpha.view(B, T, H, D)
        erase = erase.view(B, T, H, D)
        write = write.view(B, T, H, D)
        if use_triton(x, D):
            if T > self.chunk_size:
                from noxl.kernels.gd2_chunked import gd2_chunked_fwd

                y, _ = gd2_chunked_fwd(q, k, v, alpha, erase, write, self.chunk_size)
            else:
                from noxl.kernels.delta_seq import gd2_seq_fwd

                y = gd2_seq_fwd(q, k, v, alpha, erase, write)
        else:
            state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
            outputs = []
            for t in range(T):
                state, y_t = self._update(
                    state, q[:, t], k[:, t], v[:, t], alpha[:, t], erase[:, t], write[:, t]
                )
                outputs.append(y_t)
            y = torch.stack(outputs, dim=1)
        y = y * F.silu(z)
        return self.out_proj(y.reshape(B, T, H * D))

    def _update(self, state, q_t, k_t, v_t, alpha_t, erase_t, write_t):
        state = alpha_t.unsqueeze(-2) * state
        bk = alpha_t * erase_t * k_t
        pred = (state * bk.unsqueeze(2)).sum(dim=-1)
        state = state - pred.unsqueeze(-1) * k_t.unsqueeze(2)
        wv = write_t * v_t
        state = state + wv.unsqueeze(-1) * k_t.unsqueeze(2)
        y_t = (state * q_t.unsqueeze(2)).sum(dim=-1)
        return state, y_t

    def init_state(self, batch_size: int, device: torch.device) -> dict:
        shape = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        return {"mem": torch.zeros(shape, device=device)}

    def step(self, x: torch.Tensor, state: dict):
        B = x.shape[0]
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, H, D), dim=-1)
        v = self.v_proj(x).view(B, H, D)
        z = self.gate_proj(x).view(B, H, D)
        alpha, erase, write = self._gates(x)
        alpha = alpha.view(B, H, D)
        erase = erase.view(B, H, D)
        write = write.view(B, H, D)
        if use_triton(x, D):
            from noxl.kernels.recurrent import gd2_step

            y, state["mem"] = gd2_step(q, k, v, alpha, erase, write, state["mem"])
        else:
            state["mem"], y = self._update(state["mem"], q, k, v, alpha, erase, write)
        y = y * F.silu(z)
        return self.out_proj(y.reshape(B, 1, H * D)), state
