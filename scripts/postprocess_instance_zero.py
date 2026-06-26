"""Rename training_free outputs to sample.py filenames and split by object."""
import argparse
import csv
import re
import shutil
from pathlib import Path


def sample_py_filename(prompt, sample_idx=0):
    return re.sub(r"[^\w\s]", "", prompt).replace(", ", "_") + f"_{sample_idx}.png"


def sanitize_prompt(prompt, max_len=100):
    return re.sub(r"[^\w\s]", "", str(prompt)).replace(" ", "_")[:max_len]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", required=True)
    p.add_argument("--raw_dir", required=True, help="training_free zero/ directory")
    p.add_argument("--out_root", required=True, help="instance root, e.g. .../results/instance/Snoopy")
    p.add_argument("--method", default="feature_zero_798_857_1004_145")
    p.add_argument("--sample_idx", type=int, default=0)
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    out_root = Path(args.out_root)

    with open(args.csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    copied = 0
    missing = []
    for row in rows:
        obj = row["object"]
        prompt = row["prompt"]
        idx = int(row["idx"])
        seed = int(row["seed"])
        raw_name = f"{idx}_{sanitize_prompt(prompt)}_{seed}.png"
        src = raw_dir / raw_name
        dst_name = sample_py_filename(prompt, args.sample_idx)
        dst_dir = out_root / obj / "edit" / args.method
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / dst_name
        if not src.exists():
            missing.append(str(src))
            continue
        shutil.copy2(src, dst)
        copied += 1

    print(f"Copied {copied}/{len(rows)} images to {out_root}/{{object}}/edit/{args.method}/")
    if missing:
        print(f"Missing {len(missing)} files, first: {missing[0]}")


if __name__ == "__main__":
    main()
