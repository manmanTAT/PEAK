# scripts/precompute_proto_scores_topk.py
# 读已经保存的 concept_latents_dict，一次性算出每个 timestep 的
# sum-diff scores / top-k feature_idxs / feature_vals / proto_tgt。
#
# 核心逻辑：
#   feature_scores = sum(target_concept) - sum(other_concepts)
#   feature_idxs = topk(feature_scores, k=top_k)

"""
{
    "target_concept": "nudity",
    "score_type": "sum_diff",
    "positive_only": False,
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


def compute_feature_importance_sum_diff(
    concept_latents_dict,
    target_concept,
    timestep,
):
    """
    每个 timestep 计算：
        feature_scores = target_sum - others_sum

    concept_latents_dict[class_name]: [N, T, F]
    返回:
        feature_scores: [F]
    """

    if target_concept not in concept_latents_dict:
        raise ValueError(
            f"target_concept '{target_concept}' not found. "
            f"Available keys: {list(concept_latents_dict.keys())}"
        )

    target_latents = concept_latents_dict[target_concept][:, timestep, :].float()
    target_sum = target_latents.sum(dim=0)  # [F]

    other_concepts = [k for k in concept_latents_dict.keys() if k != target_concept]

    if len(other_concepts) == 0:
        return target_sum

    other_latents = torch.cat(
        [
            concept_latents_dict[k][:, timestep, :].float()
            for k in other_concepts
        ],
        dim=0,
    )
    other_sum = other_latents.sum(dim=0)  # [F]

    feature_scores = target_sum - other_sum
    return feature_scores


@torch.no_grad()
def precompute_one_topk(
    concept_latents_dict,
    target_concept,
    top_k,
    positive_only=False,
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
        feature_scores = compute_feature_importance_sum_diff(
            concept_latents_dict=concept_latents_dict,
            target_concept=target_concept,
            timestep=timestep_idx,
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

        target_latents = concept_latents_dict[target_concept][:, timestep_idx, :].float()
        target_sum_acts = target_latents.sum(dim=0)  # [F]

        # proto_tgt 的值仍然用 target concept 自身的激活强度。
        # 这里改成 sum，对齐你的“计算 sum 然后 diff 然后 top”的要求。
        feature_vals = target_sum_acts[feature_idxs]

        proto_tgt = torch.zeros_like(target_sum_acts, dtype=torch.float32)
        proto_tgt[feature_idxs] = feature_vals

        if proto_tgt.abs().sum() > 0:
            proto_tgt = F.normalize(proto_tgt.unsqueeze(0), dim=-1)
        else:
            proto_tgt = proto_tgt.unsqueeze(0)

        result[int(timestep_idx)] = {
            "timestep_idx": int(timestep_idx),
            "top_k": int(top_k),
            "threshold": float(threshold),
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

    all_result = {
        "target_concept": args.target_concept,
        "score_type": "sum_diff",
        "positive_only": bool(args.positive_only),
        "top_ks": {},
    }

    for top_k in args.top_ks:
        all_result["top_ks"][str(top_k)] = precompute_one_topk(
            concept_latents_dict=concept_latents_dict,
            target_concept=args.target_concept,
            top_k=top_k,
            positive_only=args.positive_only,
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

python Eval/precompute_topk_tgt.py \
  --latents_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --top_ks "1,2,3,4,5,6,7,8,9,10" \
  --positive_only \
  --save_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/precomputed_topk_${SAE_LATENT_NAME}.pt"
"""
