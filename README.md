<p align="center">
  <img src="assets/logo.jpg" width="200" alt="Noxl logo">
</p>

# Noxl

A non-transformer hybrid language model. Noxl replaces softmax attention entirely with a mix of linear-time sequence mixers: selective state space layers (Mamba-2 SSD), gated delta rule fast weights (Gated DeltaNet), Gated DeltaNet-2 with decoupled erase and write gates, RWKV-7 style gated linear attention, xLSTM matrix-memory cells (mLSTM), multi-scale retention (RetNet), and a Titans style neural long-term memory, sparsely interleaved with mixture-of-experts feed-forward blocks.

[![ci](https://github.com/mel0k1/Noxl/actions/workflows/ci.yml/badge.svg)](https://github.com/mel0k1/Noxl/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-mel0k1%2FNoxl-yellow)](https://huggingface.co/mel0k1/Noxl)

## Why

Every mixer in Noxl keeps a fixed-size recurrent state, so training runs in linear time and generation costs O(1) per token with no KV cache. Instead of betting on a single architecture, Noxl interleaves complementary memory mechanisms per layer, following the hybrid recipes of Jamba, Zamba, Kimi Linear and Gated DeltaNet-2:

- **SSD** (Mamba-2): chunkwise-parallel selective scan with a scalar per-head decay, depthwise causal conv and gated RMSNorm. Training uses the cumsum-based chunk algorithm; inference uses the exact single-step recurrence.
- **DeltaNet** (gated delta rule): a matrix-valued fast weight memory updated by a surprise-driven delta rule with data-dependent decay and write strength. Exact recurrent reference implementation.
- **Gated DeltaNet-2**: decouples erase and write into channel-wise gates, `S_t = (I − k_t (b_t ⊙ k_t)ᵀ) D_t S_{t−1} + k_t (w_t ⊙ v_t)ᵀ`, with KDA-style channel-wise decay. The erase gate decides which key-side coordinates of the decayed state are removed, the write gate decides which value-side coordinates of the new content are committed — one scalar no longer does two jobs.
- **GLA** (RWKV-7 family): linear attention with per-channel data-dependent decay and a gated read, chunkwise-parallel with bounded exponentials.
- **mLSTM** (xLSTM): matrix-memory cell with scalar forget and input gates, the stabilized denominator `max(|nᵀq|, 1)`, and a chunkwise-parallel form computed fully in log space.
- **RetNet**: multi-scale retention — a matrix state with a fixed per-head exponential decay (each head keeps its own time scale), chunkwise-parallel, with a SWish gate and RMSNorm on the output.
- **Titans** (neural long-term memory): a persistent memory matrix trained online inside the forward pass with momentum, data-dependent learning rate and weight decay, read through a query. It keeps memorizing at test time.
- **MoE**: top-2 of 4 experts plus one always-on shared expert (DeepSeek style), with a switch-style load balancing loss.

There is no softmax attention anywhere in the stack.

## Architecture

| `layer_types` key | Mixer family | Paper |
| --- | --- | --- |
| `ssd` | selective SSM, structured state space duality | [Mamba-2, Dao and Gu 2024](https://arxiv.org/abs/2405.21060) |
| `deltanet` | gated delta rule fast weights | [Gated DeltaNet, Yang et al. 2024](https://arxiv.org/abs/2412.06464) |
| `gd2` | gated delta rule, decoupled channel-wise erase and write gates | [Gated DeltaNet-2, Hatamizadeh et al. 2026](https://arxiv.org/abs/2605.22791) |
| `gla` | gated linear attention, vector-valued decay | [RWKV-7 Goose, Peng et al. 2025](https://arxiv.org/abs/2503.14456), [GLA, Yang et al. 2023](https://arxiv.org/abs/2312.06635) |
| `mlstm` | matrix-memory LSTM with scalar forget and input gates | [xLSTM, Beck et al. 2024](https://arxiv.org/abs/2405.04517) |
| `retnet` | multi-scale retention with per-head exponential decay | [RetNet, Sun et al. 2023](https://arxiv.org/abs/2307.08621) |
| `titans` | neural long-term memory | [Titans, Behrouz et al. 2025](https://arxiv.org/abs/2501.00663) |

The default schedule is `["ssd", "deltanet", "ssd", "gd2", "ssd", "titans"]` with MoE on odd layers. Everything is plain PyTorch: reference implementations chosen for correctness and readability, not for kernel-level throughput.

## Kernels

`noxl/kernels` ships Triton kernels for the hot paths, validated against the PyTorch references in interpreter mode:

- `ssd_chunked`: chunkwise SSD forward as two kernels — intra-chunk masked-decay attention with in-kernel cumsum, and the sequential inter-chunk state pass;
- `delta_seq`: fused sequential delta-rule forward (one program per batch-head, the whole sequence in registers), replacing the Python time loop for training;
- `recurrent`: fused single-step updates for all four mixers, used by `generate()` for O(1) per-token inference.

The PyTorch path stays the default on CPU; on CUDA tensors every layer dispatches to the Triton path automatically. `pytest -q` compares both paths to 1e-4.

## Proof of concept

A 3.13M parameter model (vocab 65, d_model 128, schedule `ssd/deltanet/ssd/gla/ssd/titans`, MoE on layers 1/3/5) trained for 550 steps at batch 8, seq 128, lr 1e-3 cosine, in about 5 minutes on a 2-core CPU:

| metric | value |
| --- | --- |
| initial loss | 4.27 |
| final loss | 1.55 |
| wall time | ~5.5 min, CPU only |

![loss curve](assets/loss_curve.png)

Sample from the trained checkpoint, prompt `JULIET:` (temperature 0.8, top-k 40):

```
JULIET:
Be thou rot be goes died
Cussing send and but my vinders and them
the nears I'll begues have you not dadst am bhe,
I her sun of profit word, my grace thee. Heavens,
That the maw at thy pent thou recome the subject,
I st
```

The checkpoint lives on [Hugging Face](https://huggingface.co/mel0k1/Noxl).

## TinyStories run

The same stack trained longer on a distilled corpus: a 20 MB subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), byte-level BPE with a 4k vocabulary trained on the corpus itself. The model scales up to 10.01M parameters (d_model 256, 6 layers, schedule `ssd/deltanet/ssd/gd2/ssd/titans`, MoE on layers 1/3/5, tied embeddings) and trains at ~0.87 steps/s on a 2-core CPU:

| metric | value |
| --- | --- |
| tokens seen | 3.28M (0.66 epochs), batch 8 x seq 128 |
| initial loss | 8.42 |
| final train loss | 2.85 |
| final validation loss | 3.10 |
| wall time | 61.5 min, CPU only |

![TinyStories loss curve](assets/loss_curve_tinystories.png)

Sample from the final checkpoint, prompt `Once upon a time` (temperature 0.8, top-k 40):

```
Once upon a time, there was a little girl named Lily. She loved to play
outside in the sand. One day, she saw a big tree and wanted to be the best
ball in the world.Lily asked her mom, "Why can we go to the park?" Her mom
said, "I am too far for you!"Her mom said, "No, Lily, we can't go outside
and play. We can help you find something new and fun."Lily and her mom went
to the park. They saw a big slide. Lily wanted to go on the slide, but she
got scared.Her friends came over to help her.
```

Reproduce it:

```bash
python scripts/prepare_tokenizer.py --data tinystories.txt
python scripts/train_corpus.py --data tinystories.txt --steps 3200
```

## Install

```bash
git clone https://github.com/mel0k1/Noxl.git
cd Noxl
pip install -e ".[dev]"
```

## Quickstart

Smoke train (proves the whole stack learns, runs in seconds):

```bash
python -m noxl.smoke
```

Train the shakespeare POC:

```bash
python scripts/train_demo.py --steps 550
```

Generate with a trained checkpoint:

```python
import torch
from noxl import NoxlConfig, NoxlModel, generate

config = NoxlConfig(
    vocab_size=65, d_model=128, n_layers=6,
    layer_types=["ssd", "deltanet", "ssd", "gla", "ssd", "titans"],
    n_heads=4, head_dim=32, d_state=32, n_groups=2,
    moe_layers=[1, 3, 5], n_experts=4, top_k=2,
)
model = NoxlModel(config)
model.load_state_dict(torch.load(".checkpoints/noxl_poc.pt")["model"])
ids = generate(model, [0, 20, 5], n_new_tokens=100, temperature=0.8, top_k=40)
```

## Tests

`pytest -q` covers the properties that make this stack trustworthy:

- **causality**: perturbing tokens after position t changes outputs at position t exactly zero times, for every mixer and for the full model;
- **streaming equivalence**: the parallel (chunked or looped) forward pass and the single-token recurrent `step()` agree to float32 precision for all seven mixers, at batch 2 to catch broadcasting bugs;
- **kernels**: every Triton kernel (chunked SSD, delta-rule sequence, fused single steps) matches its PyTorch reference to 1e-4 in interpreter mode;
- **MoE**: routing is used by several experts, the load balancing loss is positive and finite, gradients reach the router and both expert groups, and outputs decompose exactly into routed plus shared contributions;
- **convergence**: the smoke run drops from 3.60 to below 1.0 loss and every parameter receives a gradient.

## Roadmap

Tracked as issues, contributions welcome:

- ~~xLSTM (mLSTM matrix memory with scalar gates) and RetNet (multi-scale retention)~~ done
- Hyena implicit long convolutions as an additional mixer
- Kimi Delta Attention (KDA), full erase/write decoupling ablations, and Gated DeltaNet-2 Triton chunked kernels (WY representation)
- Mamba-3 upgrade: exponential-trapezoidal discretization, complex-valued state, MIMO
- Full RWKV-7 recurrence with in-context learning rates
- TTT layers (test-time training with `torch.func`)

## References

- [Mamba-2: Transformers are SSMs](https://arxiv.org/abs/2405.21060)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791)
- [Gated Linear Attention Transformers](https://arxiv.org/abs/2312.06635)
- [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456)
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
- [Mamba-3](https://www.together.ai/blog/mamba-3)
- [Kimi Linear (KDA)](https://github.com/MoonshotAI/Kimi-Linear)
- [xLSTM](https://arxiv.org/abs/2405.04517)
- [RetNet](https://arxiv.org/abs/2307.08621)
- [Hyena Hierarchy](https://arxiv.org/abs/2302.10866)
- [TTT: Learning to Learn at Test Time](https://arxiv.org/abs/2407.04620)

## License

Apache-2.0. See [LICENSE](LICENSE).
