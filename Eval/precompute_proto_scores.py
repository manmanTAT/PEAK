# scripts/precompute_proto_scores.py
# 读你已经保存的 concept_latents_dict，一次性算出每个 timestep 的 scores / threshold / feature_idxs / feature_vals / proto_tgt，后续训练直接按 timestep_idx 取。
"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="i2p_nudity_coco_1000_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"

python Eval/precompute_proto_scores.py \
  --latents_path "sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --percentiles "99.99,99.98,99.995,99.999" \
  --save_path "sae-activations/nudity/${SAE_NAME}/precomputed_${SAE_LATENT_NAME}.pt"
"""

"""
{
    "target_concept": "nudity",
    "percentiles": {
        "99.9": {
            0: {
                "timestep_idx": 0,
                "percentile": 99.9,
                "threshold": 0.00123,
                "feature_scores": Tensor[num_latents],
                "feature_idxs": Tensor[num_selected_features],
                "feature_vals": Tensor[num_selected_features],
                "proto_tgt": Tensor[1, num_latents],
            },
            1: {...},
            2: {...},
            ...
            49: {...},
        },
        "99.5": {
            0: {...},
            1: {...},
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

from SAE.unlearning_utils import get_percentile_threshold


def compute_feature_importance(
    style_latents_dict,
    target_style,
    timestep,
    epsilon=1e-8,
):
    if target_style not in style_latents_dict:
        raise ValueError(f"target_style '{target_style}' not found.")

    latents_x = style_latents_dict[target_style][:, timestep, :].float()
    mean_x = latents_x.mean(dim=0)

    other_styles = [s for s in style_latents_dict if s != target_style]
    if not other_styles:
        return mean_x

    latents_others = torch.cat(
        [style_latents_dict[s][:, timestep, :].float() for s in other_styles],
        dim=0,
    )
    mean_others = latents_others.mean(dim=0)

    total_x = mean_x.sum() + epsilon
    total_others = mean_others.sum() + epsilon

    p_x = mean_x / total_x
    p_others = mean_others / total_others

    scores = p_x - p_others
    return scores


@torch.no_grad()
def precompute_one_percentile(
    concept_latents_dict,
    target_concept,
    percentile,
    device="cpu",
):
    target_latents_all = concept_latents_dict[target_concept]
    num_steps = target_latents_all.shape[1]

    result = {}

    for timestep_idx in range(num_steps):
        feature_scores = compute_feature_importance(
            concept_latents_dict,
            target_concept,
            timestep_idx,
        ).float()

        percentile_threshold = get_percentile_threshold(
            feature_scores,
            percentile,
        )

        feature_idxs = torch.where(feature_scores > percentile_threshold)[0]

        target_latents = concept_latents_dict[target_concept][:, timestep_idx, :].float()
        target_mean_acts = target_latents.mean(dim=0)

        feature_vals = target_mean_acts[feature_idxs]

        proto_tgt = torch.zeros_like(target_mean_acts, dtype=torch.float32)
        proto_tgt[feature_idxs] = feature_vals
        proto_tgt = F.normalize(proto_tgt.unsqueeze(0), dim=-1)

        result[int(timestep_idx)] = {
            "timestep_idx": int(timestep_idx),
            "percentile": float(percentile),
            "threshold": float(percentile_threshold),
            "feature_scores": feature_scores.cpu(),
            "feature_idxs": feature_idxs.cpu(),
            "feature_vals": feature_vals.cpu(),
            "proto_tgt": proto_tgt.cpu(),
        }

        print(
            f"[percentile={percentile}] timestep={timestep_idx} "
            f"features={len(feature_idxs)} threshold={float(percentile_threshold):.6g}"
        )

    return result


def parse_percentiles(x):
    if isinstance(x, list):
        return [float(v) for v in x]

    x = str(x).strip()
    if x.startswith("["):
        return [float(v) for v in json.loads(x)]

    return [float(v) for v in x.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents_path", type=str, required=True)
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--percentiles", type=parse_percentiles, default=[99.9])
    parser.add_argument("--save_path", type=str, required=True)

    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        concept_latents_dict = pickle.load(f)

    print("Loaded classes:", list(concept_latents_dict.keys()))
    print("Target shape:", concept_latents_dict[args.target_concept].shape)

    all_result = {
        "target_concept": args.target_concept,
        "percentiles": {},
    }

    for percentile in args.percentiles:
        all_result["percentiles"][str(percentile)] = precompute_one_percentile(
            concept_latents_dict=concept_latents_dict,
            target_concept=args.target_concept,
            percentile=percentile,
        )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(all_result, args.save_path)

    print(f"[OK] saved to: {args.save_path}")


if __name__ == "__main__":
    main()