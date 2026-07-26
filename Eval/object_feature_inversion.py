"""Invert concept-specific SAE features on object-template prompts.

Each object can use its own feature group.  The first N ``imagenet_templates``
are sampled with identical baseline/inversion seeds, and baseline, inverted,
and side-by-side comparison images are saved.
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
from PIL import Image, ImageDraw
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from training_free import (
    SAEAllTimestepFeatureInterventionHook,
    feature_group_tag,
    make_sample2_latents,
    sample2_baseline_images,
    sample2_prompt_embeddings,
)
from utils.template import imagenet_templates
from utils.utils import seed_everything
from visualize_tgt_feature_heatmap import load_sae, parse_int_list


def parse_concept_features(raw):
    """Parse 'Snoopy=1,2;Hello Kitty=3,4' into an ordered mapping."""
    result = {}
    for item in str(raw).split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "--concept_features entries must use NAME=id,id syntax; "
                f"got {item!r}"
            )
        concept, feature_text = item.split("=", 1)
        concept = concept.strip()
        feature_idxs = parse_int_list(feature_text)
        if not concept or not feature_idxs:
            raise ValueError(f"Invalid concept feature entry: {item!r}")
        if concept in result:
            raise ValueError(f"Duplicate concept in --concept_features: {concept!r}")
        result[concept] = feature_idxs
    if not result:
        raise ValueError("--concept_features must contain at least one concept")
    return result


def safe_name(value):
    return value.replace(" ", "_")


def save_image(image, root, concept, prompt_idx, seed):
    target = root / safe_name(concept)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"prompt_{prompt_idx:02d}_seed_{seed}.png"
    image.save(path)
    return str(path)


def labeled_comparison(baseline, inverted):
    label_height = 32
    width = baseline.width + inverted.width
    height = max(baseline.height, inverted.height) + label_height
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(baseline, (0, label_height))
    canvas.paste(inverted, (baseline.width, label_height))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), "baseline", fill="black")
    draw.text((baseline.width + 8, 9), "feature inversion", fill="black")
    return canvas


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--concept_features",
        required=True,
        help="Per-object groups, e.g. 'Snoopy=1216,1022;Hello Kitty=1216,265'.",
    )
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--invert_scale", type=float, default=1.0)
    parser.add_argument(
        "--group_mode",
        choices=["combined", "singles_combined"],
        default="combined",
        help="Invert only the full per-concept group, or every singleton plus the group.",
    )
    parser.add_argument(
        "--dtype", choices=["float16", "float32", "bfloat16"], default="float16"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--preserve_error", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    concept_features = parse_concept_features(args.concept_features)
    if args.num_prompts < 1 or args.num_prompts > len(imagenet_templates):
        raise ValueError(
            f"--num_prompts must be in [1, {len(imagenet_templates)}]"
        )

    rows = []
    for concept in concept_features:
        for prompt_idx, template in enumerate(imagenet_templates[: args.num_prompts]):
            rows.append(
                {
                    "concept": concept,
                    "prompt_idx": prompt_idx,
                    "prompt": template.format(concept),
                    "seed": args.seed + prompt_idx,
                }
            )

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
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
    for concept, feature_idxs in concept_features.items():
        for fid in feature_idxs:
            if fid < 0 or fid >= sae.num_latents:
                raise ValueError(
                    f"{concept}: feature_id={fid} is outside [0, {sae.num_latents})"
                )

    metadata = {
        "concept_features": concept_features,
        "num_prompts": args.num_prompts,
        "rows": rows,
        "hook_name": args.hook_name,
        "sae_dir": args.sae_dir,
        "sae_path": args.sae_path,
        "model_name": args.model_name,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "invert_scale": args.invert_scale,
        "group_mode": args.group_mode,
        "preserve_error": args.preserve_error,
        "scheduler": "DPMSolverMultistepScheduler",
        "intervention": "invert_selected_features_at_all_timesteps",
        "concepts": {},
    }

    for concept, feature_idxs in concept_features.items():
        concept_rows = [row for row in rows if row["concept"] == concept]
        baseline_images = []
        for start in tqdm(
            range(0, len(concept_rows), args.batch_size), desc=f"baseline {concept}"
        ):
            batch = concept_rows[start : start + args.batch_size]
            prompts = [row["prompt"] for row in batch]
            seeds = [row["seed"] for row in batch]
            images = sample2_baseline_images(
                pipe,
                prompts,
                seeds,
                args.num_inference_steps,
                args.guidance_scale,
            )
            baseline_images.extend(images)
            for baseline, row in zip(images, batch):
                save_image(
                    baseline,
                    out_dir / "baseline",
                    concept,
                    row["prompt_idx"],
                    row["seed"],
                )

        groups = [feature_idxs]
        if args.group_mode == "singles_combined":
            groups = [[fid] for fid in feature_idxs]
            if len(feature_idxs) > 1:
                groups.append(feature_idxs)
        concept_meta = {"feature_idxs": feature_idxs, "groups": {}}
        for group in groups:
            tag = feature_group_tag(group)
            group_meta = {"feature_idxs": group, "batches": []}
            hook = SAEAllTimestepFeatureInterventionHook(
                feature_idxs=group,
                sae=sae,
                intervention="invert",
                preserve_error=args.preserve_error,
                invert_scale=args.invert_scale,
            )
            for start in tqdm(
                range(0, len(concept_rows), args.batch_size),
                desc=f"invert {concept} {tag}",
            ):
                batch = concept_rows[start : start + args.batch_size]
                prompts = [row["prompt"] for row in batch]
                seeds = [row["seed"] for row in batch]
                latents = make_sample2_latents(seeds, pipe)
                prompt_embeds, negative_prompt_embeds = sample2_prompt_embeddings(
                    pipe, prompts
                )
                hook.reset()
                inverted_images = pipe.run_with_hooks(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    latents=latents,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    position_hook_dict={args.hook_name: hook},
                )
                baseline_batch = baseline_images[start : start + len(batch)]
                for baseline, inverted, row in zip(
                    baseline_batch, inverted_images, batch
                ):
                    save_image(
                        inverted,
                        out_dir / "groups" / tag / "invert",
                        concept,
                        row["prompt_idx"],
                        row["seed"],
                    )
                    save_image(
                        labeled_comparison(baseline, inverted),
                        out_dir / "groups" / tag / "compare",
                        concept,
                        row["prompt_idx"],
                        row["seed"],
                    )
                group_meta["batches"].append(
                    {"start": start, "seeds": seeds, "applied": hook.applied}
                )
            concept_meta["groups"][tag] = group_meta
        metadata["concepts"][concept] = concept_meta
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(f"[OK] saved object feature inversions to {out_dir}")


if __name__ == "__main__":
    main()
