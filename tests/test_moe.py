import torch

from noxl.moe import MoEFeedForward

D_MODEL = 32
HIDDEN = 64
N_EXPERTS = 4
TOP_K = 2


def build():
    torch.manual_seed(0)
    return MoEFeedForward(D_MODEL, HIDDEN, N_EXPERTS, TOP_K, n_shared_experts=1)


def test_output_shape_and_aux():
    moe = build()
    moe.eval()
    x = torch.randn(4, 16, D_MODEL)
    out, aux = moe(x)
    assert out.shape == x.shape
    assert aux.ndim == 0
    assert torch.isfinite(aux)
    assert aux.item() > 0


def test_gradients_reach_router_and_experts():
    moe = build()
    x = torch.randn(8, 8, D_MODEL)
    out, aux = moe(x)
    (out.sum() + aux).backward()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert any(e.w_gate.weight.grad is not None for e in moe.experts)
    assert moe.shared[0].w_gate.weight.grad is not None


def test_multiple_experts_used():
    moe = build()
    moe.eval()
    x = torch.randn(32, 32, D_MODEL)
    with torch.no_grad():
        probs = torch.softmax(moe.router(x.reshape(-1, D_MODEL)), dim=-1)
        indices = torch.topk(probs, TOP_K, dim=-1).indices
    assert len(set(indices.flatten().tolist())) >= 2


def test_shared_expert_always_active():
    moe = build()
    moe.eval()
    x = torch.randn(2, 4, D_MODEL)
    with torch.no_grad():
        out, _ = moe(x)
        flat = x.reshape(-1, D_MODEL)
        probs = torch.softmax(moe.router(flat), dim=-1)
        indices = torch.topk(probs, TOP_K, dim=-1).indices
        weights = torch.topk(probs, TOP_K, dim=-1).values
        weights = weights / weights.sum(dim=-1, keepdim=True)
        routed = torch.zeros_like(flat)
        for slot in range(TOP_K):
            chosen = indices[:, slot]
            weight = weights[:, slot]
            for expert_id, expert in enumerate(moe.experts):
                sel = chosen == expert_id
                if sel.any():
                    routed[sel] += weight[sel, None] * expert(flat[sel])
        shared_only = moe.shared[0](flat)
    assert torch.allclose(out.reshape(-1, D_MODEL), routed + shared_only, atol=1e-5)
