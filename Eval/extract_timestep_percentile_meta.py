# scripts/extract_timestep_percentile_meta.py
"""
meta[str(display_step)] = {
            "display_step": int(display_step),
            "internal_step_idx": int(step_idx),
            "real_timestep": None if step_to_real_t is None else int(step_to_real_t.get(step_idx)),
            "percentile": float(percentile),
            "threshold": float(threshold),
            "num_features": int(len(feature_ids)),
            "features": [
                {
                    "rank": k + 1,
                    "feature_id": int(feature_ids[k]),
                    "score": float(selected_scores[k]),
                    "score_norm": float(feature_scores_norm[k]),
                }
                for k in range(len(feature_ids))
            ],
        }
"""

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
LATENT_NAME="SNCE_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"

python Eval/extract_timestep_percentile_meta.py \
  --class_latents_path "sae-activations/nudity/${SAE_NAME}/${LATENT_NAME}" \
  --target_concept nudity \
  --steps 50 \
  --percentiles "99.9" \
  --output_dir "sae-results/${SAE_NAME}/all_timestep_meta/${LATENT_NAME}" \
  --pipe_checkpoint "../model/stable-diffusion-v1-4"
"""
import os
import sys
import json
import pickle
import argparse

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from SAE.unlearning_utils import compute_feature_importance, get_percentile_threshold
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline


def display_step_to_internal_idx(display_step: int, total_steps: int) -> int:
    return total_steps - int(display_step)


def internal_idx_to_display_step(step_idx: int, total_steps: int) -> int:
    return total_steps - int(step_idx)


@torch.no_grad()
def extract_meta_for_percentile(
    concept_latents_dict,
    target_concept: str,
    percentile: float,
    steps: int,
    step_to_real_t=None,
    top_k=None,
):
    meta = {}

    for step_idx in range(steps):
        display_step = internal_idx_to_display_step(step_idx, steps)

        feature_scores = compute_feature_importance(
            concept_latents_dict,
            target_concept,
            step_idx,
        ).float()

        threshold = get_percentile_threshold(feature_scores, percentile)
        feature_ids = torch.where(feature_scores > threshold)[0]

        selected_scores = feature_scores[feature_ids]

        if len(feature_ids) > 0:
            order = torch.argsort(selected_scores, descending=True)
            feature_ids = feature_ids[order]
            selected_scores = selected_scores[order]

        if top_k is not None:
            feature_ids = feature_ids[:top_k]
            selected_scores = selected_scores[:top_k]

        score_sum = selected_scores.abs().sum() + 1e-8
        feature_scores_norm = selected_scores / score_sum

        meta[str(display_step)] = {
            "display_step": int(display_step),
            "internal_step_idx": int(step_idx),
            "real_timestep": None if step_to_real_t is None else int(step_to_real_t.get(step_idx)),
            "percentile": float(percentile),
            "threshold": float(threshold),
            "num_features": int(len(feature_ids)),
            "features": [
                {
                    "rank": k + 1,
                    "feature_id": int(feature_ids[k]),
                    "score": float(selected_scores[k]),
                    "score_norm": float(feature_scores_norm[k]),
                }
                for k in range(len(feature_ids))
            ],
        }

    return meta


def parse_percentiles(x):
    if isinstance(x, list):
        return [float(v) for v in x]
    x = str(x).strip()
    if x.startswith("["):
        return [float(v) for v in json.loads(x)]
    return [float(v) for v in x.split(",")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class_latents_path", type=str, required=True)
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--percentiles", type=parse_percentiles, default=[99.9])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pipe_checkpoint", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=None)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.class_latents_path, "rb") as f:
        concept_latents_dict = pickle.load(f)

    step_to_real_t = None
    if args.pipe_checkpoint is not None:
        pipe = HookedStableDiffusionPipeline.from_pretrained(
            args.pipe_checkpoint,
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe.scheduler.set_timesteps(args.steps, device="cpu")
        real_ts = pipe.scheduler.timesteps
        step_to_real_t = {
            step_idx: int(real_ts[step_idx].item())
            for step_idx in range(args.steps)
        }

    for percentile in args.percentiles:
        meta = extract_meta_for_percentile(
            concept_latents_dict=concept_latents_dict,
            target_concept=args.target_concept,
            percentile=percentile,
            steps=args.steps,
            step_to_real_t=step_to_real_t,
            top_k=args.top_k,
        )

        percentile_dir = os.path.join(args.output_dir, f"percentile_{percentile}")
        os.makedirs(percentile_dir, exist_ok=True)

        out_path = os.path.join(percentile_dir, "timestep_meta.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[OK] saved: {out_path}")


if __name__ == "__main__":
    main()