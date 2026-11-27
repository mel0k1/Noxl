import torch
import triton
import triton.language as tl


@triton.jit
def _delta_seq_kernel(Q, K, V, GAMMA, BETA, Y, T, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    st = tl.zeros((D, D), dtype=tl.float32)
    base = pid * T * D
    for t in range(T):
        q = tl.load(Q + base + t * D + offs)
        k = tl.load(K + base + t * D + offs)
        v = tl.load(V + base + t * D + offs)
        g = tl.load(GAMMA + pid * T + t)
        b = tl.load(BETA + pid * T + t)
        st = st * g
        pred = tl.sum(st * k[None, :], axis=1)
        err = v - pred
        st = st + b * err[:, None] * k[None, :]
        y = tl.sum(st * q[None, :], axis=1)
        tl.store(Y + base + t * D + offs, y)


@triton.jit
def _gd2_seq_kernel(Q, K, V, ALPHA, ERASE, WRITE, Y, T, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    st = tl.zeros((D, D), dtype=tl.float32)
    base = pid * T * D
    for t in range(T):
        q = tl.load(Q + base + t * D + offs)
        k = tl.load(K + base + t * D + offs)
        v = tl.load(V + base + t * D + offs)
        a = tl.load(ALPHA + base + t * D + offs)
        e = tl.load(ERASE + base + t * D + offs)
        w = tl.load(WRITE + base + t * D + offs)
        st = st * a[None, :]
        bk = a * e * k
        pred = tl.sum(st * bk[None, :], axis=1)
        st = st - pred[:, None] * k[None, :]
        wv = w * v
        st = st + wv[:, None] * k[None, :]
        y = tl.sum(st * q[None, :], axis=1)
        tl.store(Y + base + t * D + offs, y)


@triton.jit
def _kda_seq_kernel(Q, K, V, ALPHA, BETA, Y, T, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    st = tl.zeros((D, D), dtype=tl.float32)
    base = pid * T * D
    for t in range(T):
        q = tl.load(Q + base + t * D + offs)
        k = tl.load(K + base + t * D + offs)
        v = tl.load(V + base + t * D + offs)
        a = tl.load(ALPHA + base + t * D + offs)
        b = tl.load(BETA + pid * T + t)
        st = st * a[None, :]
        pred = tl.sum(st * k[None, :], axis=1)
        st = st + b * (v - pred)[:, None] * k[None, :]
        y = tl.sum(st * q[None, :], axis=1)
        tl.store(Y + base + t * D + offs, y)


def delta_seq_fwd(q, k, v, gamma, beta):
    B, T, H, D = q.shape
    qh = q.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    kh = k.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    vh = v.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    gh = gamma.permute(0, 2, 1).contiguous().view(B * H, T)
    bh = beta.permute(0, 2, 1).contiguous().view(B * H, T)
    y = torch.empty_like(qh)
    _delta_seq_kernel[(B * H,)](qh, kh, vh, gh, bh, y, T, D=D)
    return y.view(B, H, T, D).permute(0, 2, 1, 3).contiguous()


def kda_seq_fwd(q, k, v, alpha, beta):
    B, T, H, D = q.shape
    qh = q.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    kh = k.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    vh = v.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    ah = alpha.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    bh = beta.permute(0, 2, 1).contiguous().view(B * H, T)
    y = torch.empty_like(qh)
    _kda_seq_kernel[(B * H,)](qh, kh, vh, ah, bh, y, T, D=D)
    return y.view(B, H, T, D).permute(0, 2, 1, 3).contiguous()


def gd2_seq_fwd(q, k, v, alpha, erase, write):
    B, T, H, D = q.shape
    qh = q.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    kh = k.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    vh = v.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    ah = alpha.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    eh = erase.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    wh = write.permute(0, 2, 1, 3).contiguous().view(B * H, T, D)
    y = torch.empty_like(qh)
    _gd2_seq_kernel[(B * H,)](qh, kh, vh, ah, eh, wh, y, T, D=D)
    return y.view(B, H, T, D).permute(0, 2, 1, 3).contiguous()
