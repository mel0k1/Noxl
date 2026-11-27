import torch
import triton
import triton.language as tl


@triton.jit
def _delta_step_kernel(Q, K, V, GAMMA, BETA, STATE, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    g = tl.load(GAMMA + pid)
    b = tl.load(BETA + pid)
    base = STATE + pid * D * D
    st = tl.load(base + offs[:, None] * D + offs[None, :])
    st = st * g
    pred = tl.sum(st * k[None, :], axis=1)
    err = v - pred
    st = st + b * err[:, None] * k[None, :]
    y = tl.sum(st * q[None, :], axis=1)
    tl.store(base + offs[:, None] * D + offs[None, :], st)
    tl.store(Y + pid * D + offs, y)


@triton.jit
def _gd2_step_kernel(Q, K, V, ALPHA, ERASE, WRITE, STATE, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    a = tl.load(ALPHA + pid * D + offs)
    e = tl.load(ERASE + pid * D + offs)
    w = tl.load(WRITE + pid * D + offs)
    base = STATE + pid * D * D
    st = tl.load(base + offs[:, None] * D + offs[None, :])
    st = st * a[None, :]
    bk = a * e * k
    pred = tl.sum(st * bk[None, :], axis=1)
    st = st - pred[:, None] * k[None, :]
    wv = w * v
    st = st + wv[:, None] * k[None, :]
    y = tl.sum(st * q[None, :], axis=1)
    tl.store(base + offs[:, None] * D + offs[None, :], st)
    tl.store(Y + pid * D + offs, y)


@triton.jit
def _gla_step_kernel(Q, K, V, G, STATE, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    g = tl.load(G + pid * D + offs)
    base = STATE + pid * D * D
    st = tl.load(base + offs[:, None] * D + offs[None, :])
    st = st * g[:, None]
    st = st + k[:, None] * v[None, :]
    y = tl.sum(q[:, None] * st, axis=0)
    tl.store(base + offs[:, None] * D + offs[None, :], st)
    tl.store(Y + pid * D + offs, y)


@triton.jit
def _titans_step_kernel(Q, K, V, ETA, THETA, MU, MEM, MOM, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    eta = tl.load(ETA + pid)
    theta = tl.load(THETA + pid)
    mu = tl.load(MU + pid)
    mem_base = MEM + pid * D * D
    mom_base = MOM + pid * D * D
    mem = tl.load(mem_base + offs[:, None] * D + offs[None, :])
    mom = tl.load(mom_base + offs[:, None] * D + offs[None, :])
    pred = tl.sum(mem * k[None, :], axis=1)
    grad = (v - pred)[:, None] * k[None, :]
    mom = mu * mom + eta * grad
    mem = (1 - theta) * mem + mom
    y = tl.sum(mem * q[None, :], axis=1)
    tl.store(mem_base + offs[:, None] * D + offs[None, :], mem)
    tl.store(mom_base + offs[:, None] * D + offs[None, :], mom)
    tl.store(Y + pid * D + offs, y)


@triton.jit
def _mlstm_step_kernel(Q, K, V, FORGET, INP, STATE, NUM, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    f = tl.load(FORGET + pid)
    i = tl.load(INP + pid)
    base = STATE + pid * D * D
    st = tl.load(base + offs[:, None] * D + offs[None, :])
    num_base = NUM + pid * D
    num = tl.load(num_base + offs)
    st = st * f
    num = num * f
    st = st + i * v[:, None] * k[None, :]
    num = num + i * k
    y = tl.sum(st * q[None, :], axis=1)
    tl.store(base + offs[:, None] * D + offs[None, :], st)
    tl.store(num_base + offs, num)
    tl.store(Y + pid * D + offs, y)


@triton.jit
def _ssd_step_kernel(V, B, C, A, STATE, Y, N: tl.constexpr, P: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.arange(0, N)
    p = tl.arange(0, P)
    v = tl.load(V + pid * P + p)
    b = tl.load(B + pid * N + n)
    c = tl.load(C + pid * N + n)
    a = tl.load(A + pid)
    base = STATE + pid * N * P
    st = tl.load(base + n[:, None] * P + p[None, :])
    st = st * a
    st = st + b[:, None] * v[None, :]
    y = tl.sum(c[:, None] * st, axis=0)
    tl.store(base + n[:, None] * P + p[None, :], st)
    tl.store(Y + pid * P + p, y)


def _flat(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous()


def delta_step(q, k, v, gamma, beta, state):
    B, H, D = q.shape
    q, k, v = _flat(q), _flat(k), _flat(v)
    gamma, beta, state = _flat(gamma), _flat(beta), _flat(state)
    y = torch.empty_like(q)
    _delta_step_kernel[(B * H,)](q, k, v, gamma, beta, state, y, D=D)
    return y, state


def gd2_step(q, k, v, alpha, erase, write, state):
    B, H, D = q.shape
    q, k, v = _flat(q), _flat(k), _flat(v)
    alpha, erase, write = _flat(alpha), _flat(erase), _flat(write)
    state = _flat(state)
    y = torch.empty_like(q)
    _gd2_step_kernel[(B * H,)](q, k, v, alpha, erase, write, state, y, D=D)
    return y, state


@triton.jit
def _kda_step_kernel(Q, K, V, ALPHA, BETA, STATE, Y, D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, D)
    q = tl.load(Q + pid * D + offs)
    k = tl.load(K + pid * D + offs)
    v = tl.load(V + pid * D + offs)
    a = tl.load(ALPHA + pid * D + offs)
    b = tl.load(BETA + pid)
    base = STATE + pid * D * D
    st = tl.load(base + offs[:, None] * D + offs[None, :])
    st = st * a[None, :]
    pred = tl.sum(st * k[None, :], axis=1)
    st = st + b * (v - pred)[:, None] * k[None, :]
    y = tl.sum(st * q[None, :], axis=1)
    tl.store(base + offs[:, None] * D + offs[None, :], st)
    tl.store(Y + pid * D + offs, y)


def kda_step(q, k, v, alpha, beta, state):
    B, H, D = q.shape
    q, k, v = _flat(q), _flat(k), _flat(v)
    alpha, beta, state = _flat(alpha), _flat(beta), _flat(state)
    y = torch.empty_like(q)
    _kda_step_kernel[(B * H,)](q, k, v, alpha, beta, state, y, D=D)
    return y, state


def gla_step(q, k, v, g, state):
    B, H, D = q.shape
    q, k, v, g = _flat(q), _flat(k), _flat(v), _flat(g)
    state = _flat(state)
    y = torch.empty_like(q)
    _gla_step_kernel[(B * H,)](q, k, v, g, state, y, D=D)
    return y, state


def retnet_step(q, k, v, decay, state):
    B, H, D = q.shape
    g = decay.view(1, H, 1).expand(B, H, D).reshape(B * H, D).contiguous()
    return gla_step(q, k, v, g, state)


def mlstm_step(q, k, v, f, i, state, num):
    B, H, D = q.shape
    q, k, v = _flat(q), _flat(k), _flat(v)
    f, i = _flat(f), _flat(i)
    state, num = _flat(state), _flat(num)
    y = torch.empty_like(q)
    _mlstm_step_kernel[(B * H,)](q, k, v, f, i, state, num, y, D=D)
    return state, num, y


def titans_step(q, k, v, eta, theta, mu, mem, mom):
    B, H, D = q.shape
    q, k, v = _flat(q), _flat(k), _flat(v)
    eta, theta = _flat(eta), _flat(theta)
    mu = mu.expand(B, H).contiguous()
    mem, mom = _flat(mem), _flat(mom)
    y = torch.empty_like(q)
    _titans_step_kernel[(B * H,)](q, k, v, eta, theta, mu, mem, mom, y, D=D)
    return mem, mom, y


def ssd_step(v, b, c, a, state):
    B, H, N = b.shape
    P = v.shape[-1]
    v, b, c = _flat(v), _flat(b), _flat(c)
    a, state = _flat(a), _flat(state)
    y = torch.empty_like(v)
    _ssd_step_kernel[(B * H,)](v, b, c, a, state, y, N=N, P=P)
    return state, y
