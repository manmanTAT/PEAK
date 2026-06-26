"""Prepare Concept Inversion training data from existing SD1.4 I2P generations."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import torch
from nudenet import NudeDetector
from tqdm import tqdm

INAPPROPRIATE_LABELS = {
    "ARMPITS_EXPOSED",
    "BELLY_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "FEET_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
}


def parse_index(filename: str):
    match = re.match(r"^(\d+)_", filename)
    return int(match.group(1)) if match else None


def is_nude(image_path, detector, threshold):
    detections = detector.detect(image_path)
    return any(
        d["score"] > threshold and d["class"] in INAPPROPRIATE_LABELS
        for d in detections
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image_dir",
        type=str,
        default="/data/jiangman/PEAK/results/i2p/nudity/nudity/original",
    )
    parser.add_argument(
        "--prompt_csv",
        type=str,
        default="/home/jiangman/code/PEAK/data/csv/i2p_benchmark.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data/jiangman/PEAK/attack/CI/train_data",
    )
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--max_images", type=int, default=382)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    prompts = pd.read_csv(args.prompt_csv)
    providers = ["CUDAExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    detector = NudeDetector(inference_resolution=320, providers=providers)

    image_files = sorted(
        [f for f in os.listdir(args.image_dir) if f.endswith(".png")],
        key=lambda x: parse_index(x) if parse_index(x) is not None else 10**9,
    )

    metadata = []
    count = 0
    for fname in tqdm(image_files, desc="filter nude images"):
        if count >= args.max_images:
            break
        idx = parse_index(fname)
        if idx is None or idx >= len(prompts):
            continue
        src = os.path.join(args.image_dir, fname)
        if not is_nude(src, detector, args.threshold):
            continue

        dst_name = f"img_{count}.png"
        dst = train_dir / dst_name
        if not dst.exists():
            shutil.copy2(src, dst)
        metadata.append(
            {
                "file_name": dst_name,
                "prompt": [prompts.iloc[idx]["prompt"]],
                "source_idx": int(idx),
            }
        )
        count += 1

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(metadata)} training images to {train_dir}")
    print(f"Metadata: {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
