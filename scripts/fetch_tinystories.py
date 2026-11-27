import argparse
import json
import os
import time
import urllib.request

URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=roneneldan%2FTinyStories&config=default&split=train"
    "&offset={offset}&length=100"
)


def fetch(url: str, attempts: int = 6):
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and i < attempts - 1:
                time.sleep(10 * (i + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/tinystories.txt")
    parser.add_argument("--target-mb", type=float, default=20.0)
    parser.add_argument("--sleep", type=float, default=1.5)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    offset = 0
    size = 0
    stories = 0
    target = args.target_mb * 1024 * 1024
    started = time.time()
    with open(args.out, "w", encoding="utf-8") as handle:
        while size < target:
            payload = fetch(URL.format(offset=offset))
            if args.sleep:
                time.sleep(args.sleep)
            rows = payload.get("rows", [])
            if not rows:
                print("no more rows at offset", offset)
                break
            for row in rows:
                text = row["row"]["text"].replace("\r\n", "\n").strip()
                if text:
                    handle.write(text + "\n")
                    size += len(text) + 1
                    stories += 1
            offset += len(rows)
            if offset % 2000 == 0:
                print(f"offset {offset}: {stories} stories, {size / 1e6:.1f} MB", flush=True)
    elapsed = time.time() - started
    print(f"done: {stories} stories, {size / 1e6:.1f} MB in {elapsed:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
