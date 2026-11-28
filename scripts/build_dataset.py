import argparse
import json
import os
import random
import time
from pathlib import Path

SOURCES = {
    "cosmopedia": {
        "repo": "HuggingFaceTB/smollm-corpus",
        "config": "cosmopedia-v2",
        "split": "train",
    },
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
    },
    "fineweb2_ru": {
        "repo": "HuggingFaceFW/fineweb-2",
        "config": "rus_Cyrl",
        "split": "train",
    },
    "tinystories": {
        "repo": "roneneldan/TinyStories",
        "config": "default",
        "split": "train",
    },
}


def retry_next(iterator, attempts: int = 8, base: float = 5.0):
    for i in range(attempts):
        try:
            return next(iterator)
        except StopIteration:
            return None
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(base * (2**i))
    return None


def stream_source(name: str, skip_rows: int):
    from datasets import load_dataset

    spec = SOURCES[name]
    ds = load_dataset(spec["repo"], spec["config"], split=spec["split"], streaming=True)
    if skip_rows > 0:
        ds = ds.skip(skip_rows)
    return iter(ds)


def collect(
    name: str, target_bytes: int, min_chars: int, parts_dir: Path, state: dict, sleep: float
):
    part_path = parts_dir / f"{name}.txt"
    done = state.get(name, {"rows": 0, "bytes": 0})
    if done["bytes"] >= target_bytes and part_path.exists():
        print(f"[{name}] уже собрано {done['bytes'] / 1e6:.1f}M байт — пропуск")
        return done
    it = stream_source(name, done["rows"])
    started = time.time()
    handle = open(part_path, "a", encoding="utf-8")
    while done["bytes"] < target_bytes:
        row = retry_next(it)
        if row is None:
            print(f"[{name}] источник исчерпан на {done['bytes'] / 1e6:.1f}M байт")
            break
        text = str(row.get("text", "")).replace("\r\n", "\n").strip()
        if len(text) >= min_chars:
            handle.write(text + "\n")
            done["bytes"] += len(text.encode("utf-8")) + 1
        done["rows"] += 1
        if done["rows"] % 1000 == 0:
            rate = done["bytes"] / max(1e-9, time.time() - started)
            print(
                f"[{name}] rows {done['rows']} bytes {done['bytes'] / 1e6:.1f}M "
                f"({rate / 1e6:.2f} MB/s)",
                flush=True,
            )
            handle.flush()
            state[name] = done
        if sleep:
            time.sleep(sleep)
    handle.close()
    state[name] = done
    return done


def merge(parts_dir: Path, out_path: str, seed: int):
    import array

    files = sorted(parts_dir.glob("*.txt"))
    offsets = []
    total = 0
    for part in files:
        starts = array.array("q", [0])
        with open(part, "rb") as handle:
            pos = 0
            for line in handle:
                pos += len(line)
                starts.append(pos)
        offsets.append(starts)
        total += len(starts) - 1
    order = random.Random(seed).sample(range(total), total)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for idx in order:
            remaining = idx
            for part, starts in zip(files, offsets):
                count = len(starts) - 1
                if remaining < count:
                    with open(part, "rb") as handle:
                        handle.seek(starts[remaining])
                        line = handle.readline().decode("utf-8").rstrip("\n")
                    out.write(line + "\n")
                    break
                remaining -= count
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/mix_ru_en.txt")
    parser.add_argument("--target-mb", type=float, default=300.0)
    parser.add_argument(
        "--shares",
        default="cosmopedia=40,fineweb_edu=20,fineweb2_ru=30,tinystories=10",
    )
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    shares = {}
    for chunk in args.shares.split(","):
        key, _, value = chunk.partition("=")
        shares[key.strip()] = float(value)
    total_share = sum(shares.values())
    if abs(total_share - 100.0) > 1e-6:
        raise SystemExit(f"sum of shares is {total_share}, expected 100")

    target_bytes = args.target_mb * 1024 * 1024
    parts_dir = Path(os.path.dirname(os.path.abspath(args.out))) / "mix_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    state_path = parts_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    for name, share in shares.items():
        if name not in SOURCES:
            raise SystemExit(f"unknown source: {name}")
        budget = target_bytes * share / 100.0
        print(f"[{name}] цель {budget / 1e6:.1f}M байт ({share:.0f}%)")
        collect(name, int(budget), args.min_chars, parts_dir, state, args.sleep)
        state_path.write_text(json.dumps(state, indent=2))

    lines = merge(parts_dir, args.out, args.seed)
    total_bytes = os.path.getsize(args.out)
    stats = {name: state.get(name, {}).get("bytes", 0) for name in shares}
    meta = {
        "out": args.out,
        "target_mb": args.target_mb,
        "shares": shares,
        "seed": args.seed,
        "lines": lines,
        "bytes": total_bytes,
        "bytes_per_source": stats,
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(f"готово: {lines} строк, {total_bytes / 1e6:.1f} MB -> {args.out}")
    for name, chars in stats.items():
        print(f"  {name}: {chars / 1e6:.1f}M байт ({chars / max(1, total_bytes) * 100:.1f}%)")


if __name__ == "__main__":
    main()
