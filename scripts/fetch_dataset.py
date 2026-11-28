import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo", default="")
    parser.add_argument("--target-mb", type=float, default=1500.0)
    parser.add_argument(
        "--shares",
        default="cosmopedia=40,fineweb_edu=20,fineweb2_ru=30,tinystories=10",
    )
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.repo:
        try:
            from huggingface_hub import hf_hub_download, list_repo_files

            token = os.environ.get("HF_TOKEN")
            names = list_repo_files(args.repo, repo_type="dataset", token=token)
            if "mix_ru_en.txt" in names:
                path = hf_hub_download(
                    args.repo, "mix_ru_en.txt", repo_type="dataset", token=token
                )
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                shutil.copyfile(path, args.out)
            else:
                part_names = sorted(n for n in names if n.startswith("mix_ru_en.part"))
                if not part_names:
                    raise RuntimeError(f"{args.repo} has no mix_ru_en.txt or parts")
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                with open(args.out, "wb") as out:
                    for name in part_names:
                        path = hf_hub_download(
                            args.repo, name, repo_type="dataset", token=token
                        )
                        with open(path, "rb") as handle:
                            shutil.copyfileobj(handle, out)
            print(f"dataset {args.out} <- {args.repo}")
            return
        except Exception as exc:
            print(f"download from {args.repo} failed: {exc}")
    subprocess.check_call(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "build_dataset.py"),
            "--out", args.out,
            "--target-mb", str(args.target_mb),
            "--shares", args.shares,
            "--min-chars", str(args.min_chars),
            "--seed", str(args.seed),
        ]
    )


if __name__ == "__main__":
    main()
