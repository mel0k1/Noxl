import argparse
import os

FILES = ["model.safetensors", "training.pt", "losses.json", "config.json", "tokenizer.json"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    if os.path.exists(os.path.join(args.dir, "model.safetensors")):
        print("checkpoint already present, skip fetch")
        return
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    fetched = []
    for name in FILES:
        try:
            hf_hub_download(args.repo, name, repo_type="model", token=token, local_dir=args.dir)
            fetched.append(name)
        except Exception:
            pass
    print("fetched from", args.repo, ":", ", ".join(fetched) if fetched else "nothing")


if __name__ == "__main__":
    main()
