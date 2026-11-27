import torch


def rwkv7_chunked_fwd(r, kappa, coef, v, rep, w, chunk_size):
    """Chunked WY forward for the RWKV-7 state recurrence.

    The layer's update decays the input side of the state, so the per-token
    transition acts from the right: S_t = S_{t-1} M_t + v_t rep_t^T with
    M_t = diag(w_t) - u_t z_t^T, u_t = w_t*kappa_t (input side) and
    z_t = a_t*kappa_t (input side), reads y_t = S_t r_t. Transposing the state
    turns this into the usual left-multiplying recurrence, and within a chunk
    the M_t products factorize into cumulative-decay diagonals plus rank-1
    corrections held in (U, W, B) buffers (same WY principle as the Gated
    DeltaNet-2 chunked kernel): reads and the new carry state come out as
    batched matmuls instead of per-token D x D state updates.

    Returns raw reads (before head norm, bonus and gating) and the final state
    in the layer's original orientation.
    """
    B, T, H, D = r.shape
    L = chunk_size
    NC = (T + L - 1) // L
    pad = NC * L - T
    if pad:
        pad_spec = (0, 0, 0, 0, 0, pad)
        r = torch.nn.functional.pad(r, pad_spec)
        kappa = torch.nn.functional.pad(kappa, pad_spec)
        coef = torch.nn.functional.pad(coef, pad_spec)
        v = torch.nn.functional.pad(v, pad_spec)
        rep = torch.nn.functional.pad(rep, pad_spec)
        w = torch.nn.functional.pad(w, pad_spec, value=1.0)

    def heads(x):
        return x.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4)

    r6 = heads(r)
    k6 = heads(kappa)
    c6 = heads(coef)
    v6 = heads(v)
    p6 = heads(rep)
    w6 = heads(w)
    log_w = torch.log(w6.clamp(min=1e-6))
    state = torch.zeros(B, H, D, D, device=r.device, dtype=r.dtype)
    outputs = []
    for c in range(NC):
        rc, kc, cc, vc, pc, wc = (
            r6[:, :, c], k6[:, :, c], c6[:, :, c], v6[:, :, c], p6[:, :, c], w6[:, :, c]
        )
        wbar = log_w[:, :, c].cumsum(dim=2).exp()  # (B, H, L, D)
        wbar_prev = torch.cat(
            [torch.ones_like(wbar[:, :, :1]), wbar[:, :, :-1]], dim=2
        )  # cumprod up to t-1
        u_rows, w_rows, b_rows = [], [], []
        u_prev = w_prev = b_prev = None
        for t in range(L):
            wt, kt, ct = wc[:, :, t], kc[:, :, t], cc[:, :, t]
            ut = wt * kt
            zt = ct
            if t == 0:
                u_row = ut.new_zeros(B, H, L, D)
                u_row[:, :, 0] = zt
                w_row = ut.new_zeros(B, H, L, D)
                w_row[:, :, 0] = ut
                b_row = ut.new_zeros(B, H, L, D)
                b_row[:, :, 0] = pc[:, :, 0]
            else:
                g = (u_prev * ut.unsqueeze(2)).sum(-1)  # (B, H, L): u_t^T U_{t-1}
                u_row = wt.unsqueeze(2) * u_prev - zt.unsqueeze(2) * g.unsqueeze(-1)
                u_row[:, :, t] = zt
                w_row = w_prev.clone()
                w_row[:, :, t] = wbar_prev[:, :, t] * ut
                gb = (b_prev * ut.unsqueeze(2)).sum(-1)
                b_row = wt.unsqueeze(2) * b_prev - zt.unsqueeze(2) * gb.unsqueeze(-1)
                b_row[:, :, t] = pc[:, :, t]
            u_rows.append(u_row)
            w_rows.append(w_row)
            b_rows.append(b_row)
            u_prev, w_prev, b_prev = u_row, w_row, b_row
        u = torch.stack(u_rows, dim=2)  # (B, H, L, L, D): [t, s, q]
        w_mat = torch.stack(w_rows, dim=2)  # [t, s, q]
        b_mat = torch.stack(b_rows, dim=2)  # [t, j, q]
        g_reads = (u * rc.unsqueeze(3)).sum(-1)  # U_t[:, s] . r_t
        rho = wbar * rc - (w_mat * g_reads.unsqueeze(-1)).sum(3)  # M-product x r_t
        y1 = (state.unsqueeze(2) @ rho.unsqueeze(-1)).squeeze(-1)  # S_c rho_t
        phi = (b_mat * rc.unsqueeze(3)).sum(-1)  # B_{t, j} . r_t
        y2 = phi @ vc  # sum_j v_j (B_{t,j} . r_t)
        outputs.append(y1 + y2)
        u_last = u[:, :, -1]  # [s, q]: U_L[q, s]
        w_last = w_mat[:, :, -1]  # [s, r]: W_L[r, s]
        b_last = b_mat[:, :, -1]  # [j, q]: B_L[q, j]
        state = (
            state * wbar[:, :, -1].unsqueeze(2)
            - (state @ w_last.transpose(-1, -2)) @ u_last
            + vc.transpose(-1, -2) @ b_last
        )
    y = torch.cat(outputs, dim=2)  # (B, H, NC*L, D)
    y = y.permute(0, 2, 1, 3).reshape(B, NC * L, H, D)
    return y[:, :T].to(r.dtype), state.to(r.dtype)
