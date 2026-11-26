import torch
import triton
import triton.language as tl


@triton.jit
def _ssd_intra_kernel(V, LA, B, C, Y, L: tl.constexpr, N: tl.constexpr, P: tl.constexpr):
    pid = tl.program_id(0)
    lp = tl.arange(0, L)
    nn = tl.arange(0, N)
    pp = tl.arange(0, P)
    la = tl.load(LA + pid * L + lp)
    la_cum = tl.cumsum(la, axis=0)
    cmat = tl.load(C + pid * L * N + lp[:, None] * N + nn[None, :])
    v_base = V + pid * L * P
    b_base = B + pid * L * N
    acc = tl.zeros((L, P), dtype=tl.float32)
    for m in range(L):
        bm = tl.load(b_base + m * N + nn)
        la_m = tl.sum(tl.where(lp == m, la_cum, 0.0), axis=0)
        cb = tl.sum(cmat * bm[None, :], axis=1)
        coef = tl.exp(la_cum - la_m) * cb
        coef = tl.where(lp >= m, coef, 0.0)
        vm = tl.load(v_base + m * P + pp)
        acc += coef[:, None] * vm[None, :]
    tl.store(Y + pid * L * P + lp[:, None] * P + pp[None, :], acc)


@triton.jit
def _ssd_inter_kernel(V, LA, B, C, Y, NC, L: tl.constexpr, N: tl.constexpr, P: tl.constexpr):
    pid = tl.program_id(0)
    lp = tl.arange(0, L)
    nn = tl.arange(0, N)
    pp = tl.arange(0, P)
    st = tl.zeros((N, P), dtype=tl.float32)
    for c in range(NC):
        la = tl.load(LA + pid * NC * L + c * L + lp)
        la_cum = tl.cumsum(la, axis=0)
        la_last = tl.sum(tl.where(lp == L - 1, la_cum, 0.0), axis=0)
        pdec = tl.exp(la_cum)
        wdec = tl.exp(la_last - la_cum)
        acc = tl.zeros((N, P), dtype=tl.float32)
        for li in range(L):
            cl = tl.load(C + pid * NC * L * N + c * L * N + li * N + nn)
            pl = tl.sum(tl.where(lp == li, pdec, 0.0), axis=0)
            wl = tl.sum(tl.where(lp == li, wdec, 0.0), axis=0)
            vl = tl.load(V + pid * NC * L * P + c * L * P + li * P + pp)
            y_l = pl * tl.sum(cl[:, None] * st, axis=0)
            tl.store(Y + pid * NC * L * P + c * L * P + li * P + pp, y_l)
            bl = tl.load(B + pid * NC * L * N + c * L * N + li * N + nn)
            acc += wl * bl[:, None] * vl[None, :]
        st = tl.exp(la_last) * st + acc


def ssd_chunked_fwd(v, la, b, c, chunk_size):
    B, T, H, P = v.shape
    N = c.shape[-1]
    G = b.shape[2]
    L = chunk_size
    NC = (T + L - 1) // L
    pad = NC * L - T
    if pad:
        v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad))
        la = torch.nn.functional.pad(la, (0, 0, 0, pad, 0, 0))
        b = torch.nn.functional.pad(b, (0, 0, 0, 0, 0, pad))
        c = torch.nn.functional.pad(c, (0, 0, 0, 0, 0, pad))
    bh = b.repeat_interleave(H // G, dim=2)
    ch = c.repeat_interleave(H // G, dim=2)
    v6 = v.view(B, NC, L, H, P).permute(0, 3, 1, 2, 4).contiguous()
    la6 = la.view(B, NC, L, H).permute(0, 3, 1, 2).contiguous()
    bh6 = bh.view(B, NC, L, H, N).permute(0, 3, 1, 2, 4).contiguous()
    ch6 = ch.view(B, NC, L, H, N).permute(0, 3, 1, 2, 4).contiguous()
    y_intra = torch.empty_like(v6)
    _ssd_intra_kernel[(B * H * NC,)](v6, la6, bh6, ch6, y_intra, L=L, N=N, P=P)
    y_inter = torch.empty_like(v6)
    _ssd_inter_kernel[(B * H,)](v6, la6, bh6, ch6, y_inter, NC, L=L, N=N, P=P)
    y = y_intra + y_inter
    y = y.view(B, H, NC, L, P).permute(0, 2, 3, 1, 4).reshape(B, NC * L, H, P)
    return y[:, :T]
