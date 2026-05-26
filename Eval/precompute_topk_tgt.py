# scripts/precompute_proto_scores_topk.py
# 读已经保存的 concept_latents_dict，一次性算出每个 timestep 的
# sum-diff scores / top-k feature_idxs / feature_vals / proto_tgt。
#
# 核心逻辑：
#   feature_scores = sum(target_concept) - sum(other_concepts)
#   feature_idxs = topk(feature_scores, k=top_k)

"""
{
    "target_concept": str,
    "score_type": str,
    "proto_value_type": str,
    "lambda_other": float,
    "positive_only": bool,
    "top_ks": {
        "32": {
            0: {
                "timestep_idx": 0,
                "top_k": 32,
                "threshold": ...,
                "feature_scores": Tensor[num_latents],
                "feature_idxs": Tensor[32],
                "feature_vals": Tensor[32],
                "proto_tgt": Tensor[1, num_latents],
            },
            1: {...},
            ...
        },
        "64": {
            0: {...},
            ...
        }
    }
}
"""

import os
import sys
import json
import pickle
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F


def ensure_tensor_dict(concept_latents_dict):
    out = {}
    for k, v in concept_latents_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v
        else:
            out[k] = torch.tensor(v)
    return out


def compute_feature_stats(
    concept_latents_dict,
    target_concept,
    timestep,
):
    if target_concept not in concept_latents_dict:
        raise ValueError(
            f"target_concept '{target_concept}' not found. "
            f"Available keys: {list(concept_latents_dict.keys())}"
        )

    target_latents = concept_latents_dict[target_concept][:, timestep, :].float()
    target_sum = target_latents.sum(dim=0)  # [F]
    target_mean = target_latents.mean(dim=0)

    other_concepts = [k for k in concept_latents_dict.keys() if k != target_concept]

    if len(other_concepts) == 0:
        other_sum = torch.zeros_like(target_sum)
        other_mean = torch.zeros_like(target_mean)
        return target_sum, target_mean, other_sum, other_mean

    other_latents = torch.cat(
        [
            concept_latents_dict[k][:, timestep, :].float()
            for k in other_concepts
        ],
        dim=0,
    )
    other_sum = other_latents.sum(dim=0)  # [F]
    other_mean = other_latents.mean(dim=0)
    return target_sum, target_mean, other_sum, other_mean

def compute_feature_scores(target_sum, target_mean, other_sum, other_mean, score_type, lambda_other=1.0, eps=1e-8):
    if score_type == "sum_diff":
        return target_sum - other_sum
    if score_type == "mean_diff":
        return target_mean - other_mean
    if score_type == "ratio":
        return target_mean / (other_mean + eps)
    if score_type == "specificity":
        return target_mean - lambda_other * other_mean
    if score_type == "target_only":
        return target_mean
    raise ValueError(f"Unknown score_type={score_type}")

def compute_proto_values(
    target_sum,
    target_mean,
    other_sum,
    other_mean,
    feature_scores,
    feature_idxs,
    proto_value_type,
    eps=1e-8,
):
    if proto_value_type == "target_sum":
        return target_sum[feature_idxs]
    if proto_value_type == "target_mean":
        return target_mean[feature_idxs]
    if proto_value_type == "diff_score":
        return feature_scores[feature_idxs]
    if proto_value_type == "positive_diff_score":
        return feature_scores[feature_idxs].clamp(min=0)
    if proto_value_type == "binary":
        return torch.ones_like(feature_scores[feature_idxs])
    if proto_value_type == "zscore_diff":
        diff = target_mean - other_mean
        z = (diff - diff.mean()) / (diff.std(unbiased=False) + eps)
        return z[feature_idxs].clamp(min=0)
    raise ValueError(f"Unknown proto_value_type={proto_value_type}")


@torch.no_grad()
def precompute_one_topk(
    concept_latents_dict,
    target_concept,
    top_k,
    positive_only=False,
    score_type="sum_diff",
    proto_value_type="target_sum",
    lambda_other=1.0,
    eps=1e-8,
):
    """
    每个 timestep 取 feature_scores 最大的 top_k 个 feature。

    保存字段尽量保持和原 percentile 版本一致：
        timestep_idx
        top_k
        threshold
        feature_scores
        feature_idxs
        feature_vals
        proto_tgt

    threshold:
        top_k 中最后一个 feature 的 diff score。
    """

    target_latents_all = concept_latents_dict[target_concept]
    num_steps = target_latents_all.shape[1]
    num_features = target_latents_all.shape[2]

    top_k = int(top_k)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    result = {}

    for timestep_idx in range(num_steps):
        target_sum, target_mean, other_sum, other_mean = compute_feature_stats(
            concept_latents_dict=concept_latents_dict,
            target_concept=target_concept,
            timestep=timestep_idx,
        )
        feature_scores = compute_feature_scores(
            target_sum=target_sum,
            target_mean=target_mean,
            other_sum=other_sum,
            other_mean=other_mean,
            score_type=score_type,
            lambda_other=lambda_other,
            eps=eps,
        ).float()  # [F]

        if positive_only:
            candidate_mask = feature_scores > 0
            candidate_idxs = torch.where(candidate_mask)[0]
            candidate_scores = feature_scores[candidate_idxs]

            if candidate_idxs.numel() == 0:
                feature_idxs = torch.empty(0, dtype=torch.long)
                selected_scores = torch.empty(0, dtype=torch.float32)
                threshold = 0.0
            else:
                k = min(top_k, candidate_idxs.numel())
                selected_scores, order = torch.topk(candidate_scores, k=k, largest=True)
                feature_idxs = candidate_idxs[order]
                threshold = float(selected_scores[-1].item())
        else:
            k = min(top_k, num_features)
            selected_scores, feature_idxs = torch.topk(
                feature_scores,
                k=k,
                largest=True,
            )
            threshold = float(selected_scores[-1].item())

        feature_vals = compute_proto_values(
            target_sum=target_sum,
            target_mean=target_mean,
            other_sum=other_sum,
            other_mean=other_mean,
            feature_scores=feature_scores,
            feature_idxs=feature_idxs,
            proto_value_type=proto_value_type,
            eps=eps,
        )

        proto_tgt = torch.zeros_like(target_sum, dtype=torch.float32)
        proto_tgt[feature_idxs] = feature_vals

        if proto_tgt.abs().sum() > 0:
            proto_tgt = F.normalize(proto_tgt.unsqueeze(0), dim=-1)
        else:
            proto_tgt = proto_tgt.unsqueeze(0)

        result[int(timestep_idx)] = {
            "timestep_idx": int(timestep_idx),
            "top_k": int(top_k),
            "threshold": float(threshold),
            "score_type": score_type,
            "proto_value_type": proto_value_type,
            "target_sum": target_sum.cpu(),
            "target_mean": target_mean.cpu(),
            "other_sum": other_sum.cpu(),
            "other_mean": other_mean.cpu(),
            "feature_scores": feature_scores.cpu(),
            "feature_idxs": feature_idxs.cpu(),
            "feature_vals": feature_vals.cpu(),
            "proto_tgt": proto_tgt.cpu(),
        }

        print(
            f"[top_k={top_k}] timestep={timestep_idx} "
            f"features={len(feature_idxs)} "
            f"threshold={float(threshold):.6g} "
            f"max_score={float(feature_scores.max().item()):.6g}"
        )

    return result


def parse_top_ks(x):
    if isinstance(x, list):
        return [int(v) for v in x]

    x = str(x).strip()

    if x.startswith("["):
        return [int(v) for v in json.loads(x)]

    return [int(v.strip()) for v in x.split(",") if v.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents_path", type=str, required=True)
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--top_ks", type=parse_top_ks, default=[32])
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument(
        "--score_type",
        type=str,
        default="sum_diff",
        choices=["sum_diff", "mean_diff", "ratio", "specificity", "target_only"],
    )
    parser.add_argument(
        "--proto_value_type",
        type=str,
        default="target_sum",
        choices=["target_sum", "target_mean", "diff_score", "positive_diff_score", "binary", "zscore_diff"],
    )
    parser.add_argument("--lambda_other", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-8)

    parser.add_argument(
        "--positive_only",
        action="store_true",
        help=(
            "If set, only choose features with positive diff score. "
            "Default: choose top-k even if some scores are negative."
        ),
    )

    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        concept_latents_dict = pickle.load(f)

    concept_latents_dict = ensure_tensor_dict(concept_latents_dict)

    if args.target_concept not in concept_latents_dict:
        raise ValueError(
            f"target_concept={args.target_concept!r} not found. "
            f"Available keys: {list(concept_latents_dict.keys())}"
        )

    print("Loaded classes:", list(concept_latents_dict.keys()))
    print("Target concept:", args.target_concept)
    print("Target shape:", concept_latents_dict[args.target_concept].shape)
    print("Top ks:", args.top_ks)
    print("positive_only:", args.positive_only)
    print("score_type:", args.score_type)
    print("proto_value_type:", args.proto_value_type)

    all_result = {
        "target_concept": args.target_concept,
        "score_type": args.score_type,
        "proto_value_type": args.proto_value_type,
        "lambda_other": float(args.lambda_other),
        "positive_only": bool(args.positive_only),
        "top_ks": {},
    }

    for top_k in args.top_ks:
        all_result["top_ks"][str(top_k)] = precompute_one_topk(
            concept_latents_dict=concept_latents_dict,
            target_concept=args.target_concept,
            top_k=top_k,
            positive_only=args.positive_only,
            score_type=args.score_type,
            proto_value_type=args.proto_value_type,
            lambda_other=args.lambda_other,
            eps=args.eps,
        )

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    torch.save(all_result, args.save_path)

    print(f"[OK] saved to: {args.save_path}")


if __name__ == "__main__":
    main()

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"

CUDA_VISIBLE_DEVICES=4 python Eval/precompute_topk_tgt.py \
  --latents_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --top_ks "1,2,3,4,5,6,7,8,9,10,32" \
  --positive_only \
  --save_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/precomputed_topk_${SAE_LATENT_NAME}.pt"
"""
