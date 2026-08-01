"""Generate per-feature and combined SAE-zero style ablations.

The baseline is sampled once, then reused for every single-feature zeroing run
and for one run that zeros the full feature set. Prompts are the first N
``painting_templates`` for every requested style.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(__file__))

import torch
from diffusers import DPMSolverMultistepScheduler
from diffusers.utils.import_utils import is_xformers_available
from PIL import Image
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from training_free import (
    SAEAllTimestepFeatureInterventionHook,
    feature_group_tag,
    make_sample2_latents,
    sample2_baseline_images,
    sample2_prompt_embeddings,
)
from utils.template import painting_templates
from utils.utils import seed_everything
from visualize_tgt_feature_heatmap import load_sae, parse_int_list


DEFAULT_STYLES = ["Van Gogh", "Picasso", "Monet", "Paul Gauguin", "Caravaggio"]


def parse_styles(raw):
    return [x.strip() for x in raw.split(",") if x.strip()]


def safe_name(value):
    return value.replace(" ", "_")


def save_image(image, root, style, prompt_idx, seed):
    target = root / safe_name(style)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"prompt_{prompt_idx:02d}_seed_{seed}.png"
    image.save(path)
    return str(path)


def save_comparison(baseline, zeroed, root, style, prompt_idx, seed):
    target = root / safe_name(style)
    target.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (baseline.width + zeroed.width, max(baseline.height, zeroed.height)))
    canvas.paste(baseline, (0, 0))
    canvas.paste(zeroed, (baseline.width, 0))
    path = target / f"prompt_{prompt_idx:02d}_seed_{seed}.jpg"
    canvas.save(path)
    return str(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_idxs", required=True)
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--styles", default=",".join(DEFAULT_STYLES))
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preserve_error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--intervention", choices=["zero", "invert"], default="zero")
    parser.add_argument("--invert_scale", type=float, default=1.0)
    parser.add_argument(
        "--group_mode",
        choices=["singles_combined", "combined"],
        default="singles_combined",
        help="Run every feature separately plus the combination, or only the combination.",
    )
    args = parser.parse_args()

    feature_idxs = parse_int_list(args.feature_idxs)
    if not feature_idxs:
        raise ValueError("--feature_idxs must not be empty")
    if args.num_prompts < 1 or args.num_prompts > len(painting_templates):
        raise ValueError(f"--num_prompts must be in [1, {len(painting_templates)}]")

    styles = parse_styles(args.styles)
    rows = []
    for style in styles:
        for prompt_idx, template in enumerate(painting_templates[: args.num_prompts]):
            rows.append({
                "style": style,
                "prompt_idx": prompt_idx,
                "prompt": template.format(style),
                "seed": args.seed + prompt_idx,
            })

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name, torch_dtype=dtype, safety_checker=None
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    sae = load_sae(args, device, dtype)
    for fid in feature_idxs:
        if fid < 0 or fid >= sae.num_latents:
            raise ValueError(f"feature_id={fid} is outside [0, {sae.num_latents})")

    baseline_images = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc="baseline"):
        batch = rows[start : start + args.batch_size]
        images = sample2_baseline_images(
            pipe,
            [row["prompt"] for row in batch],
            [row["seed"] for row in batch],
            args.num_inference_steps,
            args.guidance_scale,
        )
        baseline_images.extend(images)
        for image, row in zip(images, batch):
            save_image(image, out_dir / "baseline", row["style"], row["prompt_idx"], row["seed"])

    if args.group_mode == "combined":
        feature_groups = [feature_idxs]
    else:
        feature_groups = [[fid] for fid in feature_idxs] + [feature_idxs]
    metadata = {
        "feature_idxs": feature_idxs,
        "feature_groups": feature_groups,
        "styles": styles,
        "num_prompts": args.num_prompts,
        "rows": rows,
        "hook_name": args.hook_name,
        "sae_dir": args.sae_dir,
        "model_name": args.model_name,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "preserve_error": args.preserve_error,
        "intervention": args.intervention,
        "invert_scale": args.invert_scale,
        "group_mode": args.group_mode,
        "scheduler": "DPMSolverMultistepScheduler",
        "groups": {},
    }

    for group in feature_groups:
        tag = feature_group_tag(group)
        hook = SAEAllTimestepFeatureInterventionHook(
            feature_idxs=group,
            sae=sae,
            intervention=args.intervention,
            preserve_error=args.preserve_error,
            invert_scale=args.invert_scale,
        )
        group_meta = {"feature_idxs": group, "batches": []}
        for start in tqdm(range(0, len(rows), args.batch_size), desc=tag):
            batch = rows[start : start + args.batch_size]
            prompts = [row["prompt"] for row in batch]
            seeds = [row["seed"] for row in batch]
            latents = make_sample2_latents(seeds, pipe)
            prompt_embeds, negative_prompt_embeds = sample2_prompt_embeddings(pipe, prompts)
            hook.reset()
            zero_images = pipe.run_with_hooks(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                latents=latents,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                position_hook_dict={args.hook_name: hook},
            )
            for offset, (zeroed, row) in enumerate(zip(zero_images, batch)):
                baseline = baseline_images[start + offset]
                save_image(
                    zeroed, out_dir / tag / args.intervention,
                    row["style"], row["prompt_idx"], row["seed"],
                )
                save_comparison(
                    baseline, zeroed, out_dir / tag / "compare",
                    row["style"], row["prompt_idx"], row["seed"],
                )
            group_meta["batches"].append({
                "start": start,
                "seeds": seeds,
                "applied": hook.applied,
            })
        metadata["groups"][tag] = group_meta
        with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved style {args.intervention} ablations to {out_dir}")


if __name__ == "__main__":
    main()
