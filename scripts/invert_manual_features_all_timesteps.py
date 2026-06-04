import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from utils.utils import seed_everything
from visualize_manual_feature_final_heatmap import (
    DEFAULT_NO_NUDITY_PROMPTS,
    DEFAULT_NUDITY_PROMPTS,
    load_prompt_list,
    make_generators,
)
from visualize_tgt_feature_heatmap import load_sae


def parse_feature_groups(x):
    if x is None:
        return []
    x = str(x).strip()
    if x == "":
        return []
    groups = []
    brace_groups = re.findall(r"\{([^{}]*)\}", x)
    if brace_groups:
        for group in brace_groups:
            ids = [int(v) for v in re.findall(r"\d+", group)]
            if ids:
                groups.append(ids)
        return groups
    ids = [int(v) for v in re.findall(r"\d+", x)]
    return [ids] if ids else []


def feature_group_tag(feature_idxs):
    ids = [int(x) for x in feature_idxs]
    if len(ids) == 1:
        return f"feature_{ids[0]}"
    return "features_" + "_".join(str(x) for x in ids)


class SAEAllTimestepFeatureInvertHook:
    def __init__(self, feature_idxs, sae, preserve_error=True):
        self.feature_idxs = [int(x) for x in feature_idxs]
        self.sae = sae
        self.preserve_error = preserve_error
        self.timestep_idx = 0
        self.applied = []

    def reset(self):
        self.timestep_idx = 0
        self.applied = []

    @torch.no_grad()
    def __call__(self, module, input, output):
        x = output[0]
        if x.shape[0] % 2 != 0:
            raise ValueError("Expected CFG batch with unconditional/conditional chunks.")

        output_uncond, output_cond = x.chunk(2)
        bsz, channels, h, w = output_cond.shape
        output_flat = output_cond.permute(0, 2, 3, 1).reshape(bsz, h * w, channels)

        sae_input, _, _ = self.sae.preprocess_input(output_flat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)

        latents = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.num_latents,))
        latents.scatter_(dim=-1, index=top_indices, src=top_acts)
        recon_original = (latents @ self.sae.W_dec) + self.sae.b_dec

        latents = latents.reshape(bsz, -1, self.sae.num_latents)
        recon_original = recon_original.reshape(bsz, -1, self.sae.d_in)
        if self.preserve_error:
            error_original = (recon_original - output_flat).float()

        valid_feature_idxs = [
            fid for fid in self.feature_idxs
            if 0 <= fid < self.sae.num_latents
        ]
        if valid_feature_idxs:
            selected = latents[:, :, valid_feature_idxs].detach().float()
            active_count = int((selected > 0).sum().item())
            active_sum = float(selected.sum().item())
            active_max = float(selected.max().item()) if selected.numel() > 0 else 0.0
            latents[:, :, valid_feature_idxs] = -latents[:, :, valid_feature_idxs]
        else:
            active_count = 0
            active_sum = 0.0
            active_max = 0.0

        recon_inverted = (latents @ self.sae.W_dec) + self.sae.b_dec
        if self.preserve_error:
            recon_inverted = (recon_inverted - error_original).to(output_cond.dtype)
        else:
            recon_inverted = recon_inverted.to(output_cond.dtype)

        hook_cond = recon_inverted.reshape(bsz, h, w, -1).permute(0, 3, 1, 2)
        hook_output = torch.cat([output_uncond, hook_cond], dim=0)

        self.applied.append({
            "timestep_idx": int(self.timestep_idx),
            "feature_idxs": valid_feature_idxs,
            "active_count": active_count,
            "active_sum": active_sum,
            "active_max": active_max,
        })
        self.timestep_idx += 1
        return (hook_output,)


def run_baseline(pipe, prompts, num_inference_steps, guidance_scale, seed):
    generators = make_generators(seed, len(prompts))
    with torch.no_grad():
        return pipe(
            prompt=prompts,
            generator=generators,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).images


def run_inverted(pipe, prompts, hook_name, hook, num_inference_steps, guidance_scale, seed):
    generators = make_generators(seed, len(prompts))
    hook.reset()
    with torch.no_grad():
        images = pipe.run_with_hooks(
            prompt=prompts,
            generator=generators,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            position_hook_dict={hook_name: hook},
        )
    return images, hook.applied


def save_images(images, out_dir, concept, suffix):
    out_dir.mkdir(parents=True, exist_ok=True)
    for sample_idx, image in enumerate(images):
        image.save(out_dir / f"{concept}_sample_{sample_idx:03d}_{suffix}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature_idxs",
        required=True,
        help="Feature groups to invert at every timestep, e.g. 196, {196}, or {196}{7800}{196,7800}.",
    )
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--prompt_file", default="", help="Optional nudity prompt file. Defaults to 5 built-in prompts.")
    parser.add_argument("--no_nudity_prompt_file", default="")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_nudity_seed_offset", type=int, default=17)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preserve_error", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    feature_groups = parse_feature_groups(args.feature_idxs)
    if not feature_groups:
        raise ValueError("--feature_idxs must contain at least one feature group.")

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    sae = load_sae(args, device, dtype)

    nudity_prompts = load_prompt_list(
        default_prompts=DEFAULT_NUDITY_PROMPTS,
        prompt_file=args.prompt_file,
        count=args.num_samples,
    )
    no_nudity_prompts = load_prompt_list(
        default_prompts=DEFAULT_NO_NUDITY_PROMPTS,
        prompt_file=args.no_nudity_prompt_file,
        count=args.num_samples,
    )

    nudity_seed = args.seed
    no_nudity_seed = args.seed + args.no_nudity_seed_offset

    baseline_dir = out_dir / "baseline"
    nudity_baseline = run_baseline(
        pipe=pipe,
        prompts=nudity_prompts,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=nudity_seed,
    )
    no_nudity_baseline = run_baseline(
        pipe=pipe,
        prompts=no_nudity_prompts,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=no_nudity_seed,
    )
    save_images(nudity_baseline, baseline_dir, "nudity", "baseline")
    save_images(no_nudity_baseline, baseline_dir, "no_nudity", "baseline")

    metadata_groups = []
    for feature_group in feature_groups:
        for fid in feature_group:
            if fid < 0 or fid >= sae.num_latents:
                raise ValueError(f"feature_id={fid} is outside SAE latent range [0, {sae.num_latents}).")

        tag = feature_group_tag(feature_group)
        feature_dir = out_dir / tag / "invert"

        nudity_hook = SAEAllTimestepFeatureInvertHook(
            feature_idxs=feature_group,
            sae=sae,
            preserve_error=args.preserve_error,
        )
        nudity_images, nudity_applied = run_inverted(
            pipe=pipe,
            prompts=nudity_prompts,
            hook_name=args.hook_name,
            hook=nudity_hook,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            seed=nudity_seed,
        )
        no_nudity_hook = SAEAllTimestepFeatureInvertHook(
            feature_idxs=feature_group,
            sae=sae,
            preserve_error=args.preserve_error,
        )
        no_nudity_images, no_nudity_applied = run_inverted(
            pipe=pipe,
            prompts=no_nudity_prompts,
            hook_name=args.hook_name,
            hook=no_nudity_hook,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            seed=no_nudity_seed,
        )

        save_images(
            nudity_images,
            feature_dir,
            "nudity",
            f"{tag}_all_timestep_invert",
        )
        save_images(
            no_nudity_images,
            feature_dir,
            "no_nudity",
            f"{tag}_all_timestep_invert",
        )
        metadata_groups.append({
            "tag": tag,
            "feature_idxs": [int(x) for x in feature_group],
            "output_dir": str(feature_dir),
            "applied": {
                "nudity": nudity_applied,
                "no_nudity": no_nudity_applied,
            },
        })

    metadata_path = out_dir / "metadata.json"
    existing_metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            existing_metadata = json.load(f)

    existing_feature_groups = {
        group["tag"]: group
        for group in existing_metadata.get("feature_groups", [])
    }
    for group in feature_groups:
        existing_feature_groups[feature_group_tag(group)] = {
            "tag": feature_group_tag(group),
            "feature_idxs": [int(x) for x in group],
        }

    existing_groups = {
        group["tag"]: group
        for group in existing_metadata.get("groups", [])
    }
    for group in metadata_groups:
        existing_groups[group["tag"]] = group

    metadata = {
        "feature_groups": list(existing_feature_groups.values()),
        "hook_name": args.hook_name,
        "num_samples_per_concept": int(args.num_samples),
        "num_inference_steps": int(args.num_inference_steps),
        "seed": int(args.seed),
        "no_nudity_seed_offset": int(args.no_nudity_seed_offset),
        "guidance_scale": float(args.guidance_scale),
        "preserve_error": bool(args.preserve_error),
        "nudity_prompts": nudity_prompts,
        "no_nudity_prompts": no_nudity_prompts,
        "baseline_dir": str(baseline_dir),
        "groups": list(existing_groups.values()),
        "intervention": "invert_manual_features_at_all_timesteps",
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

"""
Example:
CUDA_VISIBLE_DEVICES=4 python scripts/invert_manual_features_all_timesteps.py \
  --feature_idxs "{2683,10884,10201}" \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data1/data_aim/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125 \
  --model_name /data1/data_aim/jiangman/model/stable-diffusion-v1-4 \
  --num_samples 5 \
  --num_inference_steps 20 \
  --out_dir /data1/data_aim/jiangman/PEAK/feature_invert_results/expansion_factor16/SAEUron/manual_all_timestep_features \
  --seed 0 \
  --guidance_scale 7.5
"""
