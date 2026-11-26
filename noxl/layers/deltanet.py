import torch
import torch.nn.functional as F
from torch import nn

from noxl.kernels import use_triton


class GatedDeltaNetLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        d_head = n_heads * head_dim
        self.q_proj = nn.Linear(d_model, d_head, bias=False)
        self.k_proj = nn.Linear(d_model, d_head, bias=False)
        self.v_proj = nn.Linear(d_model, d_head, bias=False)
        self.gate_proj = nn.Linear(d_model, d_head, bias=False)
        self.gamma_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.gamma_proj.bias, -3.0)
        nn.init.constant_(self.beta_proj.bias, 0.0)
        self.out_proj = nn.Linear(d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        q = F.normalize(self.q_proj(x).view(B, T, H, D), dim=-1)
        k = F.normalize(self.k_proj(x).view(B, T, H, D), dim=-1)
        v = self.v_proj(x).view(B, T, H, D)
        z = self.gate_proj(x).view(B, T, H, D)
        gamma = torch.exp(-F.softplus(self.gamma_proj(x)))
        beta = torch.sigmoid(self.beta_proj(x))
        if use_triton(x, D):
            from noxl.kernels.delta_seq import delta_seq_fwd

            y = delta_seq_fwd(q, k, v, gamma, beta)
        else:
            state = torch.zeros(B, H, D, D, device=x.device, dtype=x.dtype)
            outputs = []
            for t in range(T):
                state, y_t = self._update(state, q[:, t], k[:, t], v[:, t], gamma[:, t], beta[:, t])
                outputs.append(y_t)
            y = torch.stack(outputs, dim=1)
        y = y * F.silu(z)
        return self.out_proj(y.reshape(B, T, H * D))

    def _update(self, state, q_t, k_t, v_t, gamma_t, beta_t):
        state = gamma_t.unsqueeze(-1).unsqueeze(-1) * state
        pred = (state * k_t.unsqueeze(2)).sum(dim=-1)
        err = v_t - pred
        state = state + beta_t.unsqueeze(-1).unsqueeze(-1) * err.unsqueeze(-1) * k_t.unsqueeze(2)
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
        gamma = torch.exp(-F.softplus(self.gamma_proj(x)))
        beta = torch.sigmoid(self.beta_proj(x))
        if use_triton(x, D):
            from noxl.kernels.recurrent import delta_step

            y, state["mem"] = delta_step(q, k, v, gamma.squeeze(1), beta.squeeze(1), state["mem"])
        else:
            state["mem"], y = self._update(
                state["mem"], q, k, v, gamma.squeeze(1), beta.squeeze(1)
            )
        y = y * F.silu(z)
        return self.out_proj(y.reshape(B, 1, H * D)), state
