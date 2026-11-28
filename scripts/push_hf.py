import argparse
import json
import os
import time

PUSH_FILES = [
    "model.safetensors",
    "training.pt",
    "config.json",
    "tokenizer.json",
    "losses.json",
    "sample.txt",
]


def current_step(out_dir):
    path = os.path.join(out_dir, "losses.json")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as handle:
        return len(json.load(handle)["train"])


def pushed_step(out_dir):
    path = os.path.join(out_dir, ".hf_pushed.json")
    if not os.path.exists(path):
        return -1
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("step", -1)


def mark_pushed(out_dir, step):
    path = os.path.join(out_dir, ".hf_pushed.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"step": step}, handle)


def push_once(out_dir, repo):
    from huggingface_hub import HfApi

    step = current_step(out_dir)
    if step <= pushed_step(out_dir):
        return
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="model",
        folder_path=out_dir,
        allow_patterns=PUSH_FILES,
        commit_message=f"checkpoint step {step}",
    )
    mark_pushed(out_dir, step)
    print(f"pushed step {step} -> {repo}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=1800)
    parser.add_argument("--stop-at", type=int, default=0)
    args = parser.parse_args()
    while True:
        try:
            push_once(args.dir, args.repo)
        except Exception as exc:
            print(f"push failed: {exc}", flush=True)
        if not args.watch:
            return
        if args.stop_at and current_step(args.dir) >= args.stop_at:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
