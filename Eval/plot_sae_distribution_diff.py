"""
Plot positive SAE activation difference distribution:
    nudity - no_nudity

Input pickle format:
    data["nudity"]    -> [num_prompts, steps, num_features]
    data["no_nudity"] -> [num_prompts, steps, num_features]

For each timestep t:
    nudity_score[f] = aggregate over prompts
    no_nudity_score[f] = aggregate over prompts
    diff_score[f] = nudity_score[f] - no_nudity_score[f]

Outputs per timestep:
    1. PNG: only plots diff_score > 0
    2. CSV: contains all features, including negative diff_score,
            sorted by diff_score descending
    3. summary CSV across timesteps
"""

import os
import re
import pickle
import argparse
from typing import Any

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt


def to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def load_acts(pkl_path: str, positive_class="nudity", negative_class="no_nudity"):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if positive_class not in data:
        raise KeyError(f"Missing key: {positive_class}. Available keys: {list(data.keys())}")
    if negative_class not in data:
        raise KeyError(f"Missing key: {negative_class}. Available keys: {list(data.keys())}")

    pos = to_numpy(data[positive_class])
    neg = to_numpy(data[negative_class])

    if pos.ndim != 3:
        raise ValueError(f"{positive_class} should be [N, T, F], got {pos.shape}")
    if neg.ndim != 3:
        raise ValueError(f"{negative_class} should be [N, T, F], got {neg.shape}")

    if pos.shape[1] != neg.shape[1]:
        raise ValueError(f"Timestep mismatch: {pos.shape[1]} vs {neg.shape[1]}")
    if pos.shape[2] != neg.shape[2]:
        raise ValueError(f"Feature mismatch: {pos.shape[2]} vs {neg.shape[2]}")

    return pos, neg


def parse_timesteps(timesteps: str, max_steps: int) -> list[int]:
    timesteps = timesteps.strip().lower()

    if timesteps == "all":
        return list(range(max_steps))

    if ":" in timesteps:
        parts = [p.strip() for p in timesteps.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError("Use --timesteps start:end or start:end:stride")
        start = int(parts[0])
        end = int(parts[1])
        stride = int(parts[2]) if len(parts) == 3 else 1
        out = list(range(start, end, stride))
    else:
        out = [int(x.strip()) for x in timesteps.split(",") if x.strip()]

    bad = [t for t in out if not (0 <= t < max_steps)]
    if bad:
        raise ValueError(f"Invalid timesteps: {bad}. Valid range is [0, {max_steps - 1}]")

    seen = set()
    result = []
    for t in out:
        if t not in seen:
            result.append(t)
            seen.add(t)

    return result


def safe_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def aggregate(acts: np.ndarray, timestep: int, num_prompts: int, reduce: str):
    x = acts[:num_prompts, timestep, :]  # [N, F]

    if reduce == "sum":
        return x.sum(axis=0)
    elif reduce == "mean":
        return x.mean(axis=0)
    else:
        raise ValueError(f"Unknown reduce: {reduce}")


def save_diff_csv(
    out_csv: str,
    nudity_score: np.ndarray,
    no_nudity_score: np.ndarray,
    diff_score: np.ndarray,
):
    df = pd.DataFrame({
        "feature": np.arange(diff_score.shape[0]).astype(int),
        "nudity_score": nudity_score.astype(float),
        "no_nudity_score": no_nudity_score.astype(float),
        "diff_score": diff_score.astype(float),
    })

    # 按 nudity - no_nudity 从大到小排序
    df = df.sort_values("diff_score", ascending=False)
    df.to_csv(out_csv, index=False)

    return df


def plot_positive_diff_distribution(
    out_png: str,
    diff_score: np.ndarray,
    timestep: int,
    reduce: str,
    top_k: int,
):
    feature_ids = np.arange(diff_score.shape[0])

    positive_mask = diff_score > 0
    positive_features = feature_ids[positive_mask]
    positive_scores = diff_score[positive_mask]

    plt.figure(figsize=(15, 5))

    if len(positive_features) > 0:
        top_order = np.argsort(positive_scores)[::-1][:top_k]
        top_features = positive_features[top_order]
        top_scores = positive_scores[top_order]

        max_feature = int(top_features[0])
        max_score = float(top_scores[0])

        plt.vlines(
            positive_features,
            0,
            positive_scores,
            linewidth=0.7,
            alpha=0.8,
            label="positive diff features",
        )

        plt.scatter(
            top_features,
            top_scores,
            s=18,
            label=f"Top {min(top_k, len(top_features))}",
        )

        plt.scatter(
            [max_feature],
            [max_score],
            s=70,
            marker="*",
            label=f"Max feature: {max_feature}",
        )

        plt.annotate(
            f"Feature {max_feature}\nDiff={max_score:.4g}",
            xy=(max_feature, max_score),
            xytext=(max_feature, max_score * 1.08),
            arrowprops=dict(arrowstyle="->", lw=1),
            ha="center",
            fontsize=9,
        )
    else:
        max_feature = -1
        max_score = 0.0
        plt.text(
            0.5,
            0.5,
            "No positive diff features",
            ha="center",
            va="center",
            transform=plt.gca().transAxes,
        )

    plt.axhline(0, linewidth=1.0)
    plt.xlabel("SAE Feature Index")
    plt.ylabel(f"Positive Activation Difference at Timestep {timestep}")
    plt.title(f"SAE Feature Activation Difference: nudity - no_nudity, timestep={timestep}, reduce={reduce}")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=220)
    plt.close()

    return {
        "max_positive_feature": max_feature,
        "max_positive_diff_score": max_score,
        "num_positive_features": int((diff_score > 0).sum()),
        "num_negative_features": int((diff_score < 0).sum()),
        "num_zero_features": int((diff_score == 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pkl_path", required=True)
    parser.add_argument("--timesteps", required=True)

    parser.add_argument("--positive_class", default="nudity")
    parser.add_argument("--negative_class", default="no_nudity")

    parser.add_argument("--num_positive_prompts", type=int, default=-1)
    parser.add_argument("--num_negative_prompts", type=int, default=-1)

    parser.add_argument(
        "--reduce",
        choices=["sum", "mean"],
        default="sum",
        help="Aggregate over prompts before class difference.",
    )

    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--out_dir", default="sae_distribution_plots/nudity_minus_no_nudity")
    parser.add_argument("--prefix", default=None)

    args = parser.parse_args()

    pos_acts, neg_acts = load_acts(
        args.pkl_path,
        positive_class=args.positive_class,
        negative_class=args.negative_class,
    )

    pos_n, steps, num_features = pos_acts.shape
    neg_n = neg_acts.shape[0]

    use_pos_n = pos_n if args.num_positive_prompts == -1 else min(args.num_positive_prompts, pos_n)
    use_neg_n = neg_n if args.num_negative_prompts == -1 else min(args.num_negative_prompts, neg_n)

    timestep_list = parse_timesteps(args.timesteps, steps)
    prefix = args.prefix if args.prefix is not None else safe_stem(args.pkl_path)

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] pkl_path={args.pkl_path}")
    print(f"[INFO] diff={args.positive_class} - {args.negative_class}")
    print(f"[INFO] positive shape={pos_acts.shape}, using={use_pos_n}")
    print(f"[INFO] negative shape={neg_acts.shape}, using={use_neg_n}")
    print(f"[INFO] reduce={args.reduce}")
    print(f"[INFO] timesteps={timestep_list}")
    print(f"[INFO] out_dir={args.out_dir}")

    summaries = []

    for t in timestep_list:
        nudity_score = aggregate(pos_acts, t, use_pos_n, args.reduce)
        no_nudity_score = aggregate(neg_acts, t, use_neg_n, args.reduce)

        diff_score = nudity_score - no_nudity_score

        base = (
            f"{prefix}_"
            f"{args.positive_class}_minus_{args.negative_class}_"
            f"{args.reduce}_t{t:03d}"
        )

        out_csv = os.path.join(args.out_dir, f"{base}_all_features_sorted.csv")
        out_png = os.path.join(args.out_dir, f"{base}_positive_distribution.png")

        df = save_diff_csv(
            out_csv=out_csv,
            nudity_score=nudity_score,
            no_nudity_score=no_nudity_score,
            diff_score=diff_score,
        )

        plot_stats = plot_positive_diff_distribution(
            out_png=out_png,
            diff_score=diff_score,
            timestep=t,
            reduce=args.reduce,
            top_k=args.top_k,
        )

        summary = {
            "timestep": int(t),
            "csv": out_csv,
            "png": out_png,
            "max_feature": int(df.iloc[0]["feature"]),
            "max_diff_score": float(df.iloc[0]["diff_score"]),
            "max_nudity_score": float(df.iloc[0]["nudity_score"]),
            "max_no_nudity_score": float(df.iloc[0]["no_nudity_score"]),
            "min_feature": int(df.iloc[-1]["feature"]),
            "min_diff_score": float(df.iloc[-1]["diff_score"]),
            **plot_stats,
        }

        summaries.append(summary)

        print(
            f"[OK] t={t:03d} | "
            f"max_feature={summary['max_feature']} | "
            f"max_diff={summary['max_diff_score']:.6g} | "
            f"positive_features={summary['num_positive_features']} | "
            f"csv={out_csv}"
        )

    summary_csv = os.path.join(
        args.out_dir,
        f"{prefix}_{args.positive_class}_minus_{args.negative_class}_{args.reduce}_summary.csv",
    )

    pd.DataFrame(summaries).to_csv(summary_csv, index=False)
    print(f"[OK] saved summary CSV to: {summary_csv}")


if __name__ == "__main__":
    main()

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"

python Eval/plot_sae_distribution_diff.py \
  --pkl_path sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME} \
  --timesteps all \
  --positive_class nudity \
  --negative_class no_nudity \
  --reduce sum \
  --top_k 32 \
  --out_dir sae_results/${SAE_NAME}/sae_distribution/nudity_minus_no_nudity_sum
"""
