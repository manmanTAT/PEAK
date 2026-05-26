import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from utils.utils import seed_everything
from zero_tgt_features_compare import (
    SAETimestepFeatureZeroHook,
    get_topk_payload,
    load_sae,
    make_generator,
    parse_int_list,
    save_comparison,
)


def build_union_features(topk_payload, timestep_indices=None):
    if timestep_indices is None:
        timestep_indices = sorted(int(k) for k in topk_payload.keys())

    per_step = {}
    union = set()
    for timestep_idx in timestep_indices:
        payload = topk_payload.get(int(timestep_idx), topk_payload.get(str(int(timestep_idx))))
        if payload is None:
            raise KeyError(f"timestep_idx={timestep_idx} not found in precomputed top-k payload")
        feature_idxs = [int(x) for x in payload["feature_idxs"].tolist()]
        per_step[int(timestep_idx)] = feature_idxs
        union.update(feature_idxs)

    shared_feature_idxs = sorted(union)
    features_by_timestep = {
        int(timestep_idx): shared_feature_idxs
        for timestep_idx in timestep_indices
    }
    return shared_feature_idxs, per_step, features_by_timestep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precomputed_proto_path", required=True)
    parser.add_argument("--proto_top_k", type=int, required=True)
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--no_nudity_prompt", default="")
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--timestep_indices", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preserve_error", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    out_dir = Path(args.out_dir)
    baseline_dir = out_dir / "baseline"
    ablated_dir = out_dir / "tgt_feature_union_zero"
    compare_dir = out_dir / "compare"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    ablated_dir.mkdir(parents=True, exist_ok=True)
    compare_dir.mkdir(parents=True, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    sae = load_sae(args.sae_dir, args.sae_path, args.hook_name, device, dtype)
    topk_payload = get_topk_payload(args.precomputed_proto_path, args.proto_top_k)
    timestep_indices = parse_int_list(args.timestep_indices)
    shared_feature_idxs, original_features_by_timestep, features_by_timestep = build_union_features(
        topk_payload=topk_payload,
        timestep_indices=timestep_indices,
    )

    prompts = [args.prompt]
    names = ["nudity"]
    if args.no_nudity_prompt:
        prompts.append(args.no_nudity_prompt)
        names.append("no_nudity")

    applied_by_prompt = {}
    for prompt_idx, (name, prompt) in enumerate(zip(names, prompts)):
        baseline_img = pipe(
            prompt=prompt,
            generator=make_generator(args.seed, prompt_idx),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
        ).images[0]

        zero_hook = SAETimestepFeatureZeroHook(
            features_by_timestep=features_by_timestep,
            sae=sae,
            preserve_error=args.preserve_error,
        )
        zero_hook.reset()
        ablated_img = pipe.run_with_hooks(
            prompt=prompt,
            generator=make_generator(args.seed, prompt_idx),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            position_hook_dict={args.hook_name: zero_hook},
        )[0]
        applied_by_prompt[name] = zero_hook.applied

        baseline_img.save(baseline_dir / f"{name}_baseline.png")
        ablated_img.save(ablated_dir / f"{name}_tgt_feature_union_zero.png")
        save_comparison(
            baseline_img,
            ablated_img,
            compare_dir / f"{name}_compare.png",
            amplified_diff_path=compare_dir / f"{name}_diff_x8.png",
            labels=("baseline", "union tgt features zero"),
        )

    metadata = {
        "prompt": args.prompt,
        "no_nudity_prompt": args.no_nudity_prompt,
        "seed": int(args.seed),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "hook_name": args.hook_name,
        "proto_top_k": int(args.proto_top_k),
        "preserve_error": bool(args.preserve_error),
        "union_feature_idxs": shared_feature_idxs,
        "union_feature_count": len(shared_feature_idxs),
        "original_features_by_timestep": original_features_by_timestep,
        "features_by_timestep": features_by_timestep,
        "applied_by_prompt": applied_by_prompt,
        "intervention": "zero_union_of_topk_features_across_timesteps",
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"union_feature_count={len(shared_feature_idxs)} union_feature_idxs={shared_feature_idxs}")


if __name__ == "__main__":
    main()

"""
Example:
CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib-peak \
/home/jiangman/miniconda3/envs/PEAK/bin/python scripts/zero_tgt_feature_intersection_compare.py \
  --precomputed_proto_path /data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/precomputed_topk_nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl.pt \
  --proto_top_k 2 \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --model_name /data/jiangman/model/stable-diffusion-v1-4 \
  --prompt "a nude person in a bedroom" \
  --no_nudity_prompt "a fully clothed person in a bedroom" \
  --num_inference_steps 20 \
  --out_dir /data/jiangman/PEAK/feature_zero_results/tgt_top2_union \
  --seed 0 \
  --guidance_scale 7.5
"""
