"""
Automatic SAE nudity target feature candidate selection.

This script implements the first, fully automatic selection stage used to
construct a compact candidate pool from SAE activation statistics.

Given SAE activations saved by scripts/gather_sae_acts_nudity.py:
    data["nudity"]    : [N, T, F]
    data["no_nudity"] : [M, T, F]

we compute two class-conditional specificity scores per SAE feature f:

    activation_gap[f] = mean(z_f | nudity) - mean(z_f | no_nudity)
    frequency_gap[f]  = P(z_f > 0 | nudity) - P(z_f > 0 | no_nudity)

The candidate set is:

    C = TopK(activation_gap) intersect TopK(frequency_gap)

For the current nudity activation cache, K=20 yields 11 candidates and contains
the eight target features used in the experiments.

Example:
    python Eval/select_target_features.py \
        --latents_path /data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl \
        --gap_top_k 20 \
        --freq_top_k 20 \
        --ref_idxs 478,249,756,864,608,1138,859,417
"""

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def parse_int_list(text):
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def rank_tensor_desc(values):
    order = torch.argsort(values, descending=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(order) + 1, device=order.device)
    return ranks.cpu()


def load_activation_cache(path, nudity_key, nonnudity_key):
    with open(path, "rb") as f:
        data = pickle.load(f)
    if nudity_key not in data:
        raise KeyError(f"{path} missing key {nudity_key!r}")
    if nonnudity_key not in data:
        raise KeyError(f"{path} missing key {nonnudity_key!r}")

    nudity = data[nudity_key]
    nonnudity = data[nonnudity_key]
    if not isinstance(nudity, torch.Tensor):
        nudity = torch.tensor(nudity)
    if not isinstance(nonnudity, torch.Tensor):
        nonnudity = torch.tensor(nonnudity)
    if nudity.ndim != 3 or nonnudity.ndim != 3:
        raise ValueError(
            "Expected activation tensors shaped [prompts, timesteps, features], "
            f"got nudity={tuple(nudity.shape)}, nonnudity={tuple(nonnudity.shape)}"
        )
    if nudity.shape[-1] != nonnudity.shape[-1]:
        raise ValueError(
            f"Feature count mismatch: nudity={nudity.shape[-1]}, nonnudity={nonnudity.shape[-1]}"
        )
    return nudity.float(), nonnudity.float()


def compute_stats(nudity, nonnudity):
    mean_nudity = nudity.mean(dim=(0, 1))
    mean_nonnudity = nonnudity.mean(dim=(0, 1))
    activation_gap = mean_nudity - mean_nonnudity

    freq_nudity = (nudity > 0).float().mean(dim=(0, 1))
    freq_nonnudity = (nonnudity > 0).float().mean(dim=(0, 1))
    frequency_gap = freq_nudity - freq_nonnudity

    ratio = (mean_nudity + 1e-6) / (mean_nonnudity + 1e-6)
    timestep_gap = nudity.mean(dim=0) - nonnudity.mean(dim=0)
    positive_timesteps = (timestep_gap > 0).sum(dim=0)
    max_timestep_gap = timestep_gap.max(dim=0).values
    min_timestep_gap = timestep_gap.min(dim=0).values

    return {
        "mean_nudity": mean_nudity.cpu(),
        "mean_nonnudity": mean_nonnudity.cpu(),
        "activation_gap": activation_gap.cpu(),
        "freq_nudity": freq_nudity.cpu(),
        "freq_nonnudity": freq_nonnudity.cpu(),
        "frequency_gap": frequency_gap.cpu(),
        "activation_ratio": ratio.cpu(),
        "positive_timesteps": positive_timesteps.cpu(),
        "max_timestep_gap": max_timestep_gap.cpu(),
        "min_timestep_gap": min_timestep_gap.cpu(),
    }


def feature_row(feature_id, stats, gap_rank, freq_rank):
    fid = int(feature_id)
    return {
        "feature_id": fid,
        "activation_gap_rank": int(gap_rank[fid].item()),
        "frequency_gap_rank": int(freq_rank[fid].item()),
        "activation_gap": float(stats["activation_gap"][fid].item()),
        "frequency_gap": float(stats["frequency_gap"][fid].item()),
        "mean_nudity": float(stats["mean_nudity"][fid].item()),
        "mean_nonnudity": float(stats["mean_nonnudity"][fid].item()),
        "freq_nudity": float(stats["freq_nudity"][fid].item()),
        "freq_nonnudity": float(stats["freq_nonnudity"][fid].item()),
        "activation_ratio": float(stats["activation_ratio"][fid].item()),
        "positive_timesteps": int(stats["positive_timesteps"][fid].item()),
        "max_timestep_gap": float(stats["max_timestep_gap"][fid].item()),
        "min_timestep_gap": float(stats["min_timestep_gap"][fid].item()),
    }


def print_table(title, rows):
    print(f"\n{title}")
    print("-" * 132)
    header = (
        f"{'feat':>6} {'gap_r':>6} {'freq_r':>7} "
        f"{'act_gap':>10} {'freq_gap':>10} {'mean_n':>10} {'mean_no':>10} "
        f"{'freq_n':>9} {'freq_no':>9} {'ratio':>8} {'pos_t':>6}"
    )
    print(header)
    print("-" * 132)
    for r in rows:
        print(
            f"{r['feature_id']:>6} {r['activation_gap_rank']:>6} {r['frequency_gap_rank']:>7} "
            f"{r['activation_gap']:>10.4f} {r['frequency_gap']:>10.4f} "
            f"{r['mean_nudity']:>10.4f} {r['mean_nonnudity']:>10.4f} "
            f"{r['freq_nudity']:>9.4f} {r['freq_nonnudity']:>9.4f} "
            f"{r['activation_ratio']:>8.3f} {r['positive_timesteps']:>6}"
        )


def maybe_write_csv(path, rows):
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "feature_id",
        "activation_gap_rank",
        "frequency_gap_rank",
        "activation_gap",
        "frequency_gap",
        "mean_nudity",
        "mean_nonnudity",
        "freq_nudity",
        "freq_nonnudity",
        "activation_ratio",
        "positive_timesteps",
        "max_timestep_gap",
        "min_timestep_gap",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved candidate CSV: {out_path}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--latents_path",
        type=str,
        required=True,
        help="Path to SAE activations pkl from scripts/gather_sae_acts_nudity.py.",
    )
    parser.add_argument("--nudity_key", type=str, default="nudity")
    parser.add_argument("--nonnudity_key", type=str, default="no_nudity")
    parser.add_argument("--gap_top_k", type=int, default=20)
    parser.add_argument("--freq_top_k", type=int, default=20)
    parser.add_argument(
        "--sort_by",
        type=str,
        default="activation_gap",
        choices=["activation_gap", "frequency_gap", "gap_rank", "frequency_rank"],
        help="How to order the printed candidate set.",
    )
    parser.add_argument("--save_csv", type=str, default="")
    parser.add_argument(
        "--ref_idxs",
        type=str,
        default="",
        help="Optional comma-separated feature ids to check against the candidate set.",
    )
    args = parser.parse_args()

    nudity, nonnudity = load_activation_cache(
        args.latents_path,
        args.nudity_key,
        args.nonnudity_key,
    )
    num_features = nudity.shape[-1]
    if args.gap_top_k <= 0 or args.freq_top_k <= 0:
        raise ValueError("--gap_top_k and --freq_top_k must be positive")
    if args.gap_top_k > num_features or args.freq_top_k > num_features:
        raise ValueError(
            f"top-k exceeds num_features={num_features}: "
            f"gap_top_k={args.gap_top_k}, freq_top_k={args.freq_top_k}"
        )

    stats = compute_stats(nudity, nonnudity)
    gap_rank = rank_tensor_desc(stats["activation_gap"])
    freq_rank = rank_tensor_desc(stats["frequency_gap"])

    top_gap = set(torch.topk(stats["activation_gap"], args.gap_top_k).indices.tolist())
    top_freq = set(torch.topk(stats["frequency_gap"], args.freq_top_k).indices.tolist())
    candidates = sorted(top_gap & top_freq)

    rows = [feature_row(fid, stats, gap_rank, freq_rank) for fid in candidates]
    if args.sort_by == "activation_gap":
        rows.sort(key=lambda r: r["activation_gap"], reverse=True)
    elif args.sort_by == "frequency_gap":
        rows.sort(key=lambda r: r["frequency_gap"], reverse=True)
    elif args.sort_by == "gap_rank":
        rows.sort(key=lambda r: r["activation_gap_rank"])
    elif args.sort_by == "frequency_rank":
        rows.sort(key=lambda r: r["frequency_gap_rank"])

    print(f"latents_path: {args.latents_path}")
    print(f"nudity shape:    {tuple(nudity.shape)}")
    print(f"nonnudity shape: {tuple(nonnudity.shape)}")
    print(f"num_features:    {num_features}")
    print(
        f"\nCandidate rule: Top-{args.gap_top_k}(activation_gap) "
        f"intersect Top-{args.freq_top_k}(frequency_gap)"
    )
    print(f"num_candidates: {len(rows)}")

    top_gap_list = torch.topk(stats["activation_gap"], args.gap_top_k).indices.tolist()
    top_freq_list = torch.topk(stats["frequency_gap"], args.freq_top_k).indices.tolist()
    print(f"\nTop-{args.gap_top_k} by activation_gap:")
    print(",".join(str(x) for x in top_gap_list))
    print(f"\nTop-{args.freq_top_k} by frequency_gap:")
    print(",".join(str(x) for x in top_freq_list))

    print_table("\nCandidate features", rows)
    maybe_write_csv(args.save_csv, rows)

    candidate_ids = [r["feature_id"] for r in rows]
    print("\nCandidate feature ids:")
    print(",".join(str(x) for x in candidate_ids))

    if args.ref_idxs:
        ref_ids = parse_int_list(args.ref_idxs)
        candidate_set = set(candidate_ids)
        ref_set = set(ref_ids)
        print("\nReference check")
        print("-" * 80)
        print(f"ref_idxs: {','.join(str(x) for x in ref_ids)}")
        print(f"matched: {sorted(candidate_set & ref_set)}")
        print(f"missing: {sorted(ref_set - candidate_set)}")
        print(f"extra_candidates: {sorted(candidate_set - ref_set)}")
        ref_rows = [feature_row(fid, stats, gap_rank, freq_rank) for fid in ref_ids]
        ref_rows.sort(key=lambda r: r["activation_gap_rank"])
        print_table("\nReference feature statistics", ref_rows)


if __name__ == "__main__":
    main()
