import argparse
import os
import time

import torch

from noxl.layers.rwkv7 import RWKV7Layer


def time_forward(layer, x, naive, repeats):
    times = []
    for _ in range(repeats):
        started = time.time()
        with torch.no_grad():
            if naive:
                states = layer.init_state(x.shape[0], x.device)
                for t in range(x.shape[1]):
                    _, states = layer.step(x[:, t : t + 1], states)
            else:
                layer(x)
        times.append(time.time() - started)
    return min(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(0)
    head_dim = args.d_model // args.n_heads
    results = []
    for chunk_size in (32, 64):
        layer = RWKV7Layer(args.d_model, args.n_heads, head_dim, chunk_size=chunk_size)
        layer.eval()
        x = torch.randn(args.batch_size, args.seq_len, args.d_model)
        t_chunk = time_forward(layer, x, False, args.repeats)
        t_naive = time_forward(layer, x, True, args.repeats)
        speedup = t_naive / t_chunk
        results.append((chunk_size, t_naive, t_chunk, speedup))
        print(
            f"chunk {chunk_size:3d}: naive {t_naive:.2f}s | "
            f"chunked {t_chunk:.2f}s | speedup {speedup:.1f}x",
            flush=True,
        )
    return results


if __name__ == "__main__":
    main()
