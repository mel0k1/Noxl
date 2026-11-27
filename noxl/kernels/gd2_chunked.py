import torch
import triton
import triton.language as tl


@triton.jit
def _gd2_ut_kernel(K, U, LR, SMAT, L: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    lrow = tl.arange(0, L)
    lcol = tl.arange(0, L)
    dd = tl.arange(0, D)
    base = pid * L * D
    krow = tl.load(K + base + lrow[:, None] * D + dd[None, :])
    lrrow = tl.load(LR + base + lrow[:, None] * D + dd[None, :])
    smat = tl.zeros((L, L), dtype=tl.float32)
    for m in range(L):
        um = tl.load(U + base + m * D + dd)
        lrm = tl.load(LR + base + m * D + dd)
        ratio = tl.exp(lrm[None, :] - lrrow)
        col = tl.sum(krow * ratio * um[None, :], axis=1)
        mask = (lrow[:, None] < m) & (lcol[None, :] == m)
        smat += tl.where(mask, col[:, None], 0.0)
    tl.store(SMAT + pid * L * L + lrow[:, None] * L + lcol[None, :], smat)


@triton.jit
def _gd2_inter_kernel(
    B, UE, M, W, C, Q, Y, ST, NC, L: tl.constexpr, D: tl.constexpr
):
    pid = tl.program_id(0)
    li = tl.arange(0, L)
    lt = tl.arange(0, L)
    ld = tl.arange(0, D)
    st = tl.zeros((D, D), dtype=tl.float32)
    for c in range(NC):
        off_ld = pid * NC * L * D + c * L * D
        off_ll = pid * NC * L * L + c * L * L
        mm = tl.load(M + off_ll + li[:, None] * L + lt[None, :])
        w = tl.load(W + off_ld + li[:, None] * D + ld[None, :])
        bv = tl.load(B + off_ld + li[:, None] * D + ld[None, :])
        ue = tl.load(UE + off_ld + li[:, None] * D + ld[None, :])
        cv = tl.load(C + off_ld + li[:, None] * D + ld[None, :])
        qv = tl.load(Q + off_ld + li[:, None] * D + ld[None, :])
        z_rows = tl.zeros((L, D), dtype=tl.float32)
        for j in range(L):
            ue_j = tl.sum(tl.where(li[:, None] == j, ue, 0.0), axis=0)
            b_j = tl.sum(tl.where(li[:, None] == j, bv, 0.0), axis=0)
            z_j = b_j - tl.sum(st * ue_j[None, :], axis=1)
            z_rows += tl.where(li[:, None] == j, z_j[None, :], 0.0)
        y = tl.zeros((L, D), dtype=tl.float32)
        for j in range(L):
            z_j = tl.sum(tl.where(li[:, None] == j, z_rows, 0.0), axis=0)
            mj = tl.sum(tl.where(li[:, None] == j, mm, 0.0), axis=0)
            mjt = tl.where(lt >= j, mj, 0.0)
            y += mjt[:, None] * z_j[None, :]
        for t in range(L):
            cq = tl.sum(tl.where(li[:, None] == t, cv * qv, 0.0), axis=0)
            y_t = tl.sum(st * cq[None, :], axis=1)
            y += tl.where(lt[:, None] == t, y_t[None, :], 0.0)
        tl.store(Y + off_ld + li[:, None] * D + ld[None, :], y)
        cl = tl.sum(tl.where(li[:, None] == L - 1, cv, 0.0), axis=0)
        st = st * cl[None, :]
        for j in range(L):
            z_j = tl.sum(tl.where(li[:, None] == j, z_rows, 0.0), axis=0)
            w_j = tl.sum(tl.where(li[:, None] == j, w, 0.0), axis=0)
            st += z_j[:, None] * w_j[None, :]
    tl.store(ST + pid * D * D + ld[:, None] * D + ld[None, :], st)


def gd2_chunked_fwd(q, k, v, alpha, erase, write, chunk_size):
    B, T, H, D = q.shape
    L = chunk_size
    NC = (T + L - 1) // L
    pad = NC * L - T
    if pad:
        q = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad))
        v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad))
        alpha = torch.nn.functional.pad(alpha, (0, 0, 0, 0, 0, pad), value=1.0)
        erase = torch.nn.functional.pad(erase, (0, 0, 0, 0, 0, pad))
        write = torch.nn.functional.pad(write, (0, 0, 0, 0, 0, pad))
    lalpha = torch.log(alpha.clamp(min=1e-6))
    lr = (
        lalpha.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous().cumsum(dim=3)
    )
    c = lr.exp()
    u = (alpha * erase * k).view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous()
    ue = c * u
    lr_last = lr[:, :, :, -1:, :]
    kw = (
        k.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous()
        * torch.exp(lr_last - lr)
    )
    q6 = q.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous()
    k6 = k.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous()
    b6 = (write * v).view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous()
    c6 = c.contiguous()
    bhnc = B * H * NC
    smat = torch.empty(B, H, NC, L, L, device=q.device, dtype=torch.float32)
    _gd2_ut_kernel[(bhnc,)](
        k.view(B, NC, L, H, D).permute(0, 3, 1, 2, 4).contiguous(), u, lr, smat, L=L, D=D
    )
    eye = torch.eye(L, device=q.device, dtype=torch.float32)
    tinv = torch.linalg.inv((eye + smat).view(B * H * NC, L, L)).view(B, H, NC, L, L)
    ratio = torch.exp(lr.unsqueeze(3) - lr.unsqueeze(4))
    n_eff = torch.triu((k6.unsqueeze(4) * q6.unsqueeze(3) * ratio).sum(-1))
    mm = tinv @ n_eff
    w = tinv @ kw
    y = torch.empty(B, H, NC, L, D, device=q.device, dtype=torch.float32)
    st = torch.empty(B * H, D, D, device=q.device, dtype=torch.float32)
    _gd2_inter_kernel[(B * H,)](
        b6, ue, mm, w, c6, q6, y, st, NC, L=L, D=D
    )
    y = (
        y.view(B, H, NC, L, D).permute(0, 2, 3, 1, 4).reshape(B, NC * L, H, D).to(q.dtype)
    )
    s_end = st.view(B, H, D, D).to(q.dtype)
    return y[:, :T], s_end
