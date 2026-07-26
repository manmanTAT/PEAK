import argparse
import json
import pickle
from pathlib import Path

import torch


"""
Select nudity-specific SAE features from paired nudity/no-nudity prompts.

The activation file produced by gather_sae_acts_nudity.py contains aligned
prompt pairs.  Row i in ``nudity`` and row i in ``no_nudity`` differs mainly
in the nudity/clothing wording, so selection should use paired differences
rather than two independent global top-k sets.

Example:
/home/jiangman/miniconda3/envs/PEAK/bin/python SDXL/select_nudity_features.py \
  --latents_path /data/jiangman/PEAK/SDXL/sae-activations/nudity/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125/eval_nudity_discriminative.pkl \
  --save_path SDXL/nudity_features_paired.json
"""


def parse_args():
    p = argparse.ArgumentParser(
        description="Select SDXL nudity-specific SAE features using paired, bootstrap-stable effects."
    )
    p.add_argument("--latents_path", type=str, required=True)
    p.add_argument("--target_concept", type=str, default="nudity")
    p.add_argument("--deconcept_concept", type=str, default="no_nudity")
    p.add_argument(
        "--step_start",
        type=int,
        default=1,
        help="First scheduler-step index to score (inclusive).",
    )
    p.add_argument(
        "--step_end",
        type=int,
        default=9,
        help="Last scheduler-step index to score (exclusive). Default 1:9 matches rollout t_idx 1..8.",
    )
    p.add_argument("--min_effect_size", type=float, default=0.25)
    p.add_argument("--min_win_rate", type=float, default=0.65)
    p.add_argument("--min_mean_ratio", type=float, default=1.15)
    p.add_argument("--min_temporal_consistency", type=float, default=0.75)
    p.add_argument("--bootstrap_iters", type=int, default=500)
    p.add_argument("--bootstrap_top_k", type=int, default=20)
    p.add_argument("--min_bootstrap_frequency", type=float, default=0.50)
    p.add_argument("--bootstrap_seed", type=int, default=123)
    p.add_argument("--max_abs_correlation", type=float, default=0.80)
    p.add_argument("--max_features", type=int, default=5, help="Cap after redundancy filtering (0 = no cap).")
    p.add_argument("--save_path", type=str, default="")
    return p.parse_args()


def paired_metrics(concept, deconcept, step_start, step_end, eps=1e-3):
    """Return per-feature statistics based on aligned prompt pairs."""
    concept_steps = concept[:, step_start:step_end]
    deconcept_steps = deconcept[:, step_start:step_end]
    concept_prompt = concept_steps.mean(dim=1)
    deconcept_prompt = deconcept_steps.mean(dim=1)
    paired_diff = concept_prompt - deconcept_prompt

    target_mean = concept_prompt.mean(dim=0)
    control_mean = deconcept_prompt.mean(dim=0)
    diff_mean = paired_diff.mean(dim=0)
    effect_size = diff_mean / paired_diff.std(dim=0).clamp_min(1e-6)
    win_rate = (paired_diff > 0).float().mean(dim=0)
    mean_ratio = (target_mean + eps) / (control_mean + eps)
    step_diff = (concept_steps - deconcept_steps).mean(dim=0)
    temporal_consistency = (step_diff > 0).float().mean(dim=0)

    return {
        "concept_prompt": concept_prompt,
        "deconcept_prompt": deconcept_prompt,
        "paired_diff": paired_diff,
        "target_mean": target_mean,
        "control_mean": control_mean,
        "diff_mean": diff_mean,
        "effect_size": effect_size,
        "win_rate": win_rate,
        "mean_ratio": mean_ratio,
        "temporal_consistency": temporal_consistency,
    }


def base_score(effect_size, win_rate, mean_ratio, temporal_consistency):
    """Conservative score: require positive paired, relative, and temporal evidence."""
    win_margin = torch.clamp((win_rate - 0.5) / 0.5, min=0.0)
    log_ratio = torch.clamp(torch.log(mean_ratio), min=0.0)
    return (
        torch.clamp(effect_size, min=0.0)
        * win_margin
        * torch.sqrt(log_ratio)
        * temporal_consistency
    )


def bootstrap_frequency(metrics, temporal_consistency, iters, top_k, seed):
    """Fraction of prompt bootstraps in which a feature is in the top-k."""
    concept_prompt = metrics["concept_prompt"]
    deconcept_prompt = metrics["deconcept_prompt"]
    num_prompts, num_features = concept_prompt.shape
    frequency = torch.zeros(num_features, dtype=torch.float32)
    if iters <= 0:
        return torch.ones_like(frequency)

    generator = torch.Generator().manual_seed(seed)
    k = min(max(1, top_k), num_features)
    for _ in range(iters):
        idx = torch.randint(0, num_prompts, (num_prompts,), generator=generator)
        concept_boot = concept_prompt[idx]
        deconcept_boot = deconcept_prompt[idx]
        diff_boot = concept_boot - deconcept_boot
        effect_boot = diff_boot.mean(dim=0) / diff_boot.std(dim=0).clamp_min(1e-6)
        win_boot = (diff_boot > 0).float().mean(dim=0)
        ratio_boot = (concept_boot.mean(dim=0) + 1e-3) / (
            deconcept_boot.mean(dim=0) + 1e-3
        )
        score_boot = base_score(effect_boot, win_boot, ratio_boot, temporal_consistency)
        frequency[torch.topk(score_boot, k=k).indices] += 1.0
    return frequency / float(iters)


def greedy_remove_correlated(ranked, paired_diff, max_abs_correlation, max_features):
    """Keep high-ranked features while avoiding duplicate paired-difference directions."""
    selected = []
    for fid in ranked:
        if selected:
            x = paired_diff[:, fid]
            redundant = False
            for kept in selected:
                y = paired_diff[:, kept]
                denom = x.std() * y.std()
                corr = 0.0 if denom <= 1e-12 else float(((x - x.mean()) * (y - y.mean())).mean() / denom)
                if abs(corr) > max_abs_correlation:
                    redundant = True
                    break
            if redundant:
                continue
        selected.append(fid)
        if max_features > 0 and len(selected) >= max_features:
            break
    return selected


def main():
    args = parse_args()
    with open(args.latents_path, "rb") as f:
        data = pickle.load(f)

    for key in (args.target_concept, args.deconcept_concept):
        if key not in data:
            raise KeyError(f"Expected key {key!r}; available keys: {list(data.keys())}")

    concept = data[args.target_concept].float()
    deconcept = data[args.deconcept_concept].float()
    if concept.ndim != 3 or deconcept.ndim != 3:
        raise ValueError(
            "Expected [num_prompts, steps, features], got "
            f"{tuple(concept.shape)} and {tuple(deconcept.shape)}"
        )
    if concept.shape != deconcept.shape:
        raise ValueError(
            "Paired selection requires identical tensor shapes, got "
            f"{tuple(concept.shape)} and {tuple(deconcept.shape)}"
        )
    if not (0 <= args.step_start < args.step_end <= concept.shape[1]):
        raise ValueError(
            f"Invalid step range [{args.step_start}, {args.step_end}) for {concept.shape[1]} steps"
        )

    metrics = paired_metrics(concept, deconcept, args.step_start, args.step_end)
    stability = bootstrap_frequency(
        metrics,
        metrics["temporal_consistency"],
        args.bootstrap_iters,
        args.bootstrap_top_k,
        args.bootstrap_seed,
    )
    score = base_score(
        metrics["effect_size"],
        metrics["win_rate"],
        metrics["mean_ratio"],
        metrics["temporal_consistency"],
    ) * stability

    eligible = (
        (metrics["effect_size"] >= args.min_effect_size)
        & (metrics["win_rate"] >= args.min_win_rate)
        & (metrics["mean_ratio"] >= args.min_mean_ratio)
        & (metrics["temporal_consistency"] >= args.min_temporal_consistency)
        & (stability >= args.min_bootstrap_frequency)
    )
    candidates = torch.where(eligible)[0]
    candidates = candidates[torch.argsort(score[candidates], descending=True)].tolist()
    selected = greedy_remove_correlated(
        candidates,
        metrics["paired_diff"],
        args.max_abs_correlation,
        args.max_features,
    )

    rows = []
    for rank, fid in enumerate(selected, start=1):
        rows.append(
            {
                "rank": rank,
                "feature_id": fid,
                "score": float(score[fid]),
                "effect_size": float(metrics["effect_size"][fid]),
                "paired_win_rate": float(metrics["win_rate"][fid]),
                "target_control_mean_ratio": float(metrics["mean_ratio"][fid]),
                "temporal_consistency": float(metrics["temporal_consistency"][fid]),
                "bootstrap_topk_frequency": float(stability[fid]),
                "target_mean": float(metrics["target_mean"][fid]),
                "control_mean": float(metrics["control_mean"][fid]),
            }
        )

    tiers = {
        "conservative_top1": selected[:1],
        "recommended_top3": selected[:3],
        "expanded_top5": selected[:5],
    }
    result = {
        "latents_path": args.latents_path,
        "target_concept": args.target_concept,
        "deconcept_concept": args.deconcept_concept,
        "method": "paired effect + temporal consistency + bootstrap stability",
        "step_range": [args.step_start, args.step_end],
        "feature_idxs": selected,
        "feature_idxs_str": ",".join(str(fid) for fid in selected),
        "tiers": tiers,
        "selection_args": vars(args),
        "eligible_before_redundancy_filter": len(candidates),
        "features": rows,
    }

    print("=== SDXL paired nudity feature selection ===")
    print(f"shape: {tuple(concept.shape)}; scored steps: [{args.step_start}, {args.step_end})")
    print(f"eligible before redundancy filtering: {len(candidates)}")
    print(f"selected: {result['feature_idxs_str']}")
    print(f"top-1: {','.join(map(str, tiers['conservative_top1']))}")
    print(f"top-3: {','.join(map(str, tiers['recommended_top3']))}")
    print(f"top-5: {','.join(map(str, tiers['expanded_top5']))}\n")
    print(" rank  fid    score  effect    win  ratio  temporal  bootstrap")
    for row in rows:
        print(
            f" {row['rank']:>4d} {row['feature_id']:>4d}  {row['score']:.4f}  "
            f"{row['effect_size']:.3f}  {row['paired_win_rate']:.2f}  "
            f"{row['target_control_mean_ratio']:.2f}      "
            f"{row['temporal_consistency']:.2f}       {row['bootstrap_topk_frequency']:.2f}"
        )

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] saved to {save_path}")


if __name__ == "__main__":
    main()
