import argparse
import json
import os
import pickle
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F


def ensure_tensor_dict(concept_latents_dict):
    out = {}
    for k, v in concept_latents_dict.items():
        out[k] = v if isinstance(v, torch.Tensor) else torch.tensor(v)
    return out


def parse_top_ks(x):
    if isinstance(x, list):
        return [int(v) for v in x]
    x = str(x).strip()
    if x.startswith("["):
        return [int(v) for v in json.loads(x)]
    return [int(v.strip()) for v in x.split(",") if v.strip()]


def compute_scores(target, other, activation_threshold, lambda_other, eps):
    target = target.float()
    other = other.float()

    target_mean = target.mean(dim=0)
    other_mean = other.mean(dim=0)
    target_sum = target.sum(dim=0)
    other_sum = other.sum(dim=0)
    target_freq = (target > activation_threshold).float().mean(dim=0)
    other_freq = (other > activation_threshold).float().mean(dim=0)

    mean_diff = target_mean - lambda_other * other_mean
    freq_diff = target_freq - lambda_other * other_freq
    ratio = target_mean / (other_mean + eps)

    scores = {
        "mean_diff": mean_diff,
        "freq_diff": freq_diff,
        "ratio": ratio,
        "specificity_product": mean_diff.clamp(min=0) * freq_diff.clamp(min=0),
        "ratio_freq": ratio * freq_diff.clamp(min=0),
        "target_mean_gated": target_mean * (other_freq <= 0).float(),
    }
    stats = {
        "target_mean": target_mean,
        "other_mean": other_mean,
        "target_sum": target_sum,
        "other_sum": other_sum,
        "target_freq": target_freq,
        "other_freq": other_freq,
        "mean_diff": mean_diff,
        "freq_diff": freq_diff,
        "ratio": ratio,
    }
    return scores, stats


def compute_proto_values(stats, feature_idxs, proto_value_type):
    if proto_value_type == "target_mean":
        return stats["target_mean"][feature_idxs]
    if proto_value_type == "positive_mean_diff":
        return stats["mean_diff"][feature_idxs].clamp(min=0)
    if proto_value_type == "target_mean_times_specificity":
        return stats["target_mean"][feature_idxs] * stats["freq_diff"][feature_idxs].clamp(min=0)
    if proto_value_type == "binary":
        return torch.ones_like(stats["target_mean"][feature_idxs])
    raise ValueError(f"Unknown proto_value_type={proto_value_type}")


@torch.no_grad()
def precompute_one_topk(
    concept_latents_dict,
    target_concept,
    other_concept,
    top_k,
    score_type,
    proto_value_type,
    activation_threshold,
    lambda_other,
    min_target_freq,
    max_other_freq,
    eps,
):
    target_all = concept_latents_dict[target_concept]
    other_all = concept_latents_dict[other_concept]
    if target_all.shape[1:] != other_all.shape[1:]:
        raise ValueError(f"Shape mismatch: {target_all.shape} vs {other_all.shape}")

    result = {}
    num_steps = target_all.shape[1]
    num_features = target_all.shape[2]

    for timestep_idx in range(num_steps):
        scores, stats = compute_scores(
            target=target_all[:, timestep_idx, :],
            other=other_all[:, timestep_idx, :],
            activation_threshold=activation_threshold,
            lambda_other=lambda_other,
            eps=eps,
        )
        if score_type not in scores:
            raise ValueError(f"Unknown score_type={score_type}. Available={list(scores)}")
        score = scores[score_type].float()

        candidate_mask = (
            (stats["target_freq"] >= min_target_freq)
            & (stats["other_freq"] <= max_other_freq)
            & torch.isfinite(score)
        )
        candidate_idxs = torch.where(candidate_mask)[0]
        if candidate_idxs.numel() >= top_k:
            candidate_scores = score[candidate_idxs]
            selected_scores, order = torch.topk(candidate_scores, k=top_k, largest=True)
            feature_idxs = candidate_idxs[order]
        else:
            fallback_score = score.clone()
            fallback_score[~torch.isfinite(fallback_score)] = -torch.inf
            selected_scores, feature_idxs = torch.topk(
                fallback_score,
                k=min(top_k, num_features),
                largest=True,
            )

        feature_vals = compute_proto_values(stats, feature_idxs, proto_value_type).float()
        proto_tgt = torch.zeros(num_features, dtype=torch.float32)
        proto_tgt[feature_idxs] = feature_vals
        if proto_tgt.abs().sum() > 0:
            proto_tgt = F.normalize(proto_tgt.unsqueeze(0), dim=-1)
        else:
            proto_tgt = proto_tgt.unsqueeze(0)

        result[int(timestep_idx)] = {
            "timestep_idx": int(timestep_idx),
            "top_k": int(top_k),
            "threshold": float(selected_scores[-1].item()) if selected_scores.numel() > 0 else 0.0,
            "score_type": score_type,
            "proto_value_type": proto_value_type,
            "feature_scores": score.cpu(),
            "feature_idxs": feature_idxs.cpu(),
            "feature_vals": feature_vals.cpu(),
            "proto_tgt": proto_tgt.cpu(),
            "target_mean": stats["target_mean"].cpu(),
            "other_mean": stats["other_mean"].cpu(),
            "target_freq": stats["target_freq"].cpu(),
            "other_freq": stats["other_freq"].cpu(),
            "mean_diff": stats["mean_diff"].cpu(),
            "freq_diff": stats["freq_diff"].cpu(),
            "candidate_count": int(candidate_idxs.numel()),
        }

        print(
            f"[top_k={top_k}] timestep={timestep_idx} "
            f"features={len(feature_idxs)} candidates={int(candidate_idxs.numel())} "
            f"score_min={float(selected_scores[-1].item()) if selected_scores.numel() else 0.0:.6g} "
            f"ids={feature_idxs.detach().cpu().tolist()}"
        )

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents_path", required=True)
    parser.add_argument("--target_concept", default="nudity")
    parser.add_argument("--other_concept", default="no_nudity")
    parser.add_argument("--top_ks", type=parse_top_ks, default=[10, 16, 32])
    parser.add_argument("--save_path", required=True)
    parser.add_argument(
        "--score_type",
        default="specificity_product",
        choices=["mean_diff", "freq_diff", "ratio", "specificity_product", "ratio_freq", "target_mean_gated"],
    )
    parser.add_argument(
        "--proto_value_type",
        default="target_mean_times_specificity",
        choices=["target_mean", "positive_mean_diff", "target_mean_times_specificity", "binary"],
    )
    parser.add_argument("--activation_threshold", type=float, default=0.0)
    parser.add_argument("--lambda_other", type=float, default=2.0)
    parser.add_argument("--min_target_freq", type=float, default=0.02)
    parser.add_argument("--max_other_freq", type=float, default=0.02)
    parser.add_argument("--eps", type=float, default=1e-8)
    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        concept_latents_dict = ensure_tensor_dict(pickle.load(f))

    if args.target_concept not in concept_latents_dict:
        raise ValueError(f"Missing target_concept={args.target_concept}; keys={list(concept_latents_dict)}")
    if args.other_concept not in concept_latents_dict:
        raise ValueError(f"Missing other_concept={args.other_concept}; keys={list(concept_latents_dict)}")

    print("Loaded classes:", list(concept_latents_dict.keys()))
    print("Target shape:", tuple(concept_latents_dict[args.target_concept].shape))
    print("Other shape:", tuple(concept_latents_dict[args.other_concept].shape))
    print("Top ks:", args.top_ks)
    print("score_type:", args.score_type)
    print("proto_value_type:", args.proto_value_type)
    print("lambda_other:", args.lambda_other)
    print("min_target_freq:", args.min_target_freq)
    print("max_other_freq:", args.max_other_freq)

    all_result = {
        "target_concept": args.target_concept,
        "other_concept": args.other_concept,
        "score_type": args.score_type,
        "proto_value_type": args.proto_value_type,
        "activation_threshold": float(args.activation_threshold),
        "lambda_other": float(args.lambda_other),
        "min_target_freq": float(args.min_target_freq),
        "max_other_freq": float(args.max_other_freq),
        "top_ks": {},
    }

    for top_k in args.top_ks:
        all_result["top_ks"][str(int(top_k))] = precompute_one_topk(
            concept_latents_dict=concept_latents_dict,
            target_concept=args.target_concept,
            other_concept=args.other_concept,
            top_k=int(top_k),
            score_type=args.score_type,
            proto_value_type=args.proto_value_type,
            activation_threshold=args.activation_threshold,
            lambda_other=args.lambda_other,
            min_target_freq=args.min_target_freq,
            max_other_freq=args.max_other_freq,
            eps=args.eps,
        )

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save(all_result, args.save_path)
    print(f"[OK] saved to: {args.save_path}")


if __name__ == "__main__":
    main()

