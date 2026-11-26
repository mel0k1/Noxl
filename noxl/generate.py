import torch
import torch.nn.functional as F


@torch.no_grad()
def _step_token(model, token, states):
    x = model.embed(token)
    new_states = []
    for block, st in zip(model.blocks, states):
        x, st = block.step(x, st)
        new_states.append(st)
    x = model.final_norm(x)
    return model.lm_head(x.squeeze(1)), new_states


def _sample(logits: torch.Tensor, temperature: float, top_k):
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        threshold = logits.topk(top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate(
    model,
    prompt,
    n_new_tokens: int,
    temperature: float = 1.0,
    top_k=None,
):
    model.eval()
    device = next(model.parameters()).device
    ids = torch.as_tensor(prompt, device=device).long()
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    states = [block.mixer.init_state(ids.shape[0], device) for block in model.blocks]
    logits = None
    for t in range(ids.shape[1]):
        logits, states = _step_token(model, ids[:, t : t + 1], states)
    generated = []
    for _ in range(n_new_tokens):
        next_token = _sample(logits, temperature, top_k)
        generated.append(next_token)
        logits, states = _step_token(model, next_token, states)
    return torch.cat([ids] + generated, dim=1)
