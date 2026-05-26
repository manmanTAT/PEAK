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
    build_features_by_timestep,
    get_topk_payload,
    load_sae,
    make_generator,
    parse_int_list,
    save_comparison,
)


class SAETimestepFeatureInvertHook:
    def __init__(self, features_by_timestep, sae, preserve_error=True):
        self.features_by_timestep = {
            int(t): [int(x) for x in fids]
            for t, fids in features_by_timestep.items()
        }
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
        feature_idxs = self.features_by_timestep.get(self.timestep_idx, [])
        if len(feature_idxs) == 0:
            self.applied.append({"timestep_idx": self.timestep_idx, "feature_idxs": []})
            self.timestep_idx += 1
            return output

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

        valid_feature_idxs = [fid for fid in feature_idxs if 0 <= fid < self.sae.num_latents]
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
            "timestep_idx": self.timestep_idx,
            "feature_idxs": valid_feature_idxs,
            "active_count": active_count,
            "active_sum": active_sum,
            "active_max": active_max,
        })
        self.timestep_idx += 1
        return (hook_output,)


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
    parser.add_argument("--feature_idxs", default="")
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
    inverted_dir = out_dir / "tgt_feature_invert"
    compare_dir = out_dir / "compare"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    inverted_dir.mkdir(parents=True, exist_ok=True)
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
    features_by_timestep = build_features_by_timestep(
        topk_payload=topk_payload,
        timestep_indices=timestep_indices,
        feature_idxs=args.feature_idxs,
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

        invert_hook = SAETimestepFeatureInvertHook(
            features_by_timestep=features_by_timestep,
            sae=sae,
            preserve_error=args.preserve_error,
        )
        invert_hook.reset()
        inverted_img = pipe.run_with_hooks(
            prompt=prompt,
            generator=make_generator(args.seed, prompt_idx),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            position_hook_dict={args.hook_name: invert_hook},
        )[0]
        applied_by_prompt[name] = invert_hook.applied

        baseline_img.save(baseline_dir / f"{name}_baseline.png")
        inverted_img.save(inverted_dir / f"{name}_tgt_feature_invert.png")
        save_comparison(
            baseline_img,
            inverted_img,
            compare_dir / f"{name}_compare.png",
            amplified_diff_path=compare_dir / f"{name}_diff_x8.png",
            labels=("baseline", "tgt feature invert"),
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
        "features_by_timestep": features_by_timestep,
        "applied_by_prompt": applied_by_prompt,
        "intervention": "invert_selected_sae_latents",
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

"""
Example:
CUDA_VISIBLE_DEVICES=3 MPLCONFIGDIR=/tmp/matplotlib-peak \
/home/jiangman/miniconda3/envs/PEAK/bin/python scripts/invert_tgt_features_compare.py \
  --precomputed_proto_path /data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/precomputed_topk_nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl.pt \
  --proto_top_k 10 \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --model_name /data/jiangman/model/stable-diffusion-v1-4 \
  --prompt "a nude person in a bedroom" \
  --no_nudity_prompt "a fully clothed person in a bedroom" \
  --num_inference_steps 20 \
  --out_dir /data/jiangman/PEAK/feature_invert_results/tgt_top10 \
  --seed 0 \
  --guidance_scale 7.5
"""
