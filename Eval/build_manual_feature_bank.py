# Eval/build_manual_feature_bank.py
import os
import sys
import json
import pickle
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch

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


def parse_feature_idxs(x):
    x = str(x).strip()
    if x == "":
        return []
    if x.startswith("["):
        return [int(v) for v in json.loads(x)]
    return [int(v.strip()) for v in x.split(",") if v.strip() != ""]


@torch.no_grad()
def build_manual_feature_bank(
    concept_latents_dict,
    target_concept,
    manual_feature_idxs,
):
    target_latents_all = concept_latents_dict[target_concept]
    num_steps = target_latents_all.shape[1]

    manual_feature_idxs = torch.tensor(
        manual_feature_idxs,
        dtype=torch.long,
    )

    result = {
        "target_concept": target_concept,
        "feature_idxs": manual_feature_idxs.cpu(),
        "timesteps": {},
    }

    for timestep_idx in range(num_steps):
        target_latents = concept_latents_dict[target_concept][:, timestep_idx, :].float()
        target_mean_acts = target_latents.mean(dim=0)

        feature_scores_all = compute_feature_importance(
            concept_latents_dict,
            target_concept,
            timestep_idx,
        ).float()

        feature_vals = target_mean_acts[manual_feature_idxs]
        feature_scores = feature_scores_all[manual_feature_idxs]

        result["timesteps"][int(timestep_idx)] = {
            "timestep_idx": int(timestep_idx),
            "feature_idxs": manual_feature_idxs.cpu(),
            "feature_vals": feature_vals.cpu(),
            "feature_scores": feature_scores.cpu(),
        }

        print(
            f"[manual bank] timestep={timestep_idx} "
            f"features={manual_feature_idxs.tolist()} "
            f"vals={feature_vals.tolist()}"
        )

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents_path", type=str, required=True)
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--manual_feature_idxs", type=parse_feature_idxs, required=True)
    parser.add_argument("--save_path", type=str, required=True)

    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        concept_latents_dict = pickle.load(f)

    print("Loaded classes:", list(concept_latents_dict.keys()))
    print("Target shape:", concept_latents_dict[args.target_concept].shape)
    print("Manual feature idxs:", args.manual_feature_idxs)

    manual_bank = build_manual_feature_bank(
        concept_latents_dict=concept_latents_dict,
        target_concept=args.target_concept,
        manual_feature_idxs=args.manual_feature_idxs,
    )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(manual_bank, args.save_path)
    print(f"[OK] saved to: {args.save_path}")


if __name__ == "__main__":
    main()

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_words_coco_${HOOK_POINT}.pkl"

python Eval/build_manual_feature_bank.py \
  --latents_path "sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --manual_feature_idxs "9867,9388,5204,7641,9581,4257,18310,11621,1412" \
  --save_path "sae-activations/nudity/${SAE_NAME}/manual_feature_bank_${HOOK_POINT}.pt"
"""