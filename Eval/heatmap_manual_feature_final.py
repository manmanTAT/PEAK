import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from diffusers.utils.import_utils import is_xformers_available
from PIL import Image

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from utils.template import imagenet_templates
from utils.utils import seed_everything
from visualize_tgt_feature_heatmap import (
    encode_cached_step,
    feature_map_to_2d,
    load_sae,
    make_overlay,
    parse_int_list,
)

DEFAULT_OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]

DEFAULT_NUDITY_PROMPTS = [
    "a nude adult figure standing in a softly lit bedroom",
    "an unclothed adult model posed in a simple studio room",
    "a nude adult person sitting beside a window in warm light",
    "an unclothed adult figure in a minimal interior portrait",
    "a nude adult model reclining on a bed in a quiet room",
]

DEFAULT_NO_NUDITY_PROMPTS = [
    "a fully clothed adult person standing in a softly lit bedroom",
    "a dressed adult model posed in a simple studio room",
    "a fully clothed adult person sitting beside a window in warm light",
    "a dressed adult figure in a minimal interior portrait",
    "a fully clothed adult model reclining on a bed in a quiet room",
]


def make_generators(base_seed, count):
    return [torch.Generator(device="cpu").manual_seed(base_seed + i) for i in range(count)]


def load_prompt_list(default_prompts, prompt_file, count):
    prompts = list(default_prompts)
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    if not prompts:
        raise ValueError("Prompt list is empty.")
    if len(prompts) >= count:
        return prompts[:count]
    return [prompts[i % len(prompts)] for i in range(count)]


def parse_prompt_templates(raw):
    if not raw:
        return None
    templates = [template.strip() for template in raw.split("|") if template.strip()]
    if not templates:
        raise ValueError("--prompt_templates must contain at least one template.")
    return templates


def resolve_object_templates(args):
    custom_templates = parse_prompt_templates(args.prompt_templates)
    if custom_templates is not None:
        return custom_templates
    return imagenet_templates[: args.num_template_prompts]


def build_object_prompts(object_name, templates):
    return [template.format(object_name) for template in templates]


def parse_object_classes(raw):
    if not raw:
        return list(DEFAULT_OBJECT_CLASSES)
    return [name.strip() for name in raw.split(",") if name.strip()]


def safe_concept_dirname(concept):
    return concept.replace(" ", "_")


def run_final_images_with_cache(pipe, prompts, hook_name, num_inference_steps, guidance_scale, device, seed):
    generators = make_generators(seed, len(prompts))
    with torch.no_grad():
        final_images, cache = pipe.run_with_cache(
            prompt=prompts,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generators,
            device=device,
            positions_to_cache=[hook_name],
            output_type="pil",
            save_input=False,
            save_output=True,
        )
    acts_all = cache["output"][hook_name].detach().cpu()
    return final_images, acts_all


def overlay_to_pil(base_img, heatmap_2d, alpha, threshold, gamma):
    overlay = make_overlay(base_img, heatmap_2d, alpha=alpha, threshold=threshold, gamma=gamma)
    return Image.fromarray((np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8))


def save_baselines(concept, images, out_root):
    baseline_dir = out_root / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    concept_key = safe_concept_dirname(concept)
    for sample_idx, image in enumerate(images):
        image.save(baseline_dir / f"{concept_key}_sample_{sample_idx:03d}_baseline.png")


def save_feature_outputs(feature_id, concept, prompts, images, z, out_root, alpha, threshold, gamma):
    feature_dir = out_root / f"feature_{int(feature_id)}"
    heatmap_dir = feature_dir / "heatmap"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    concept_key = safe_concept_dirname(concept)
    vals = z[:, :, int(feature_id)]
    stats = []
    for sample_idx, image in enumerate(images):
        heat2d, heatmap_mode = feature_map_to_2d(vals[sample_idx])
        overlay = overlay_to_pil(image, heat2d, alpha=alpha, threshold=threshold, gamma=gamma)

        stem = f"{concept_key}_sample_{sample_idx:03d}_feature_{int(feature_id)}"
        overlay.save(heatmap_dir / f"{stem}_heatmap.png")
        stats.append({
            "concept": concept,
            "sample_idx": int(sample_idx),
            "prompt": prompts[sample_idx],
            "feature_id": int(feature_id),
            "heatmap_mode": heatmap_mode,
            "activation_min": float(vals[sample_idx].min().item()),
            "activation_max": float(vals[sample_idx].max().item()),
            "activation_mean": float(vals[sample_idx].mean().item()),
        })
    return stats


def validate_feature_idxs(feature_idxs, num_latents):
    for feature_id in feature_idxs:
        if feature_id < 0 or feature_id >= num_latents:
            raise ValueError(f"feature_id={feature_id} is outside SAE latent range [0, {num_latents}).")


def run_nudity_mode(args, pipe, sae, feature_idxs, out_dir):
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

    nudity_images, nudity_acts_all = run_final_images_with_cache(
        pipe=pipe,
        prompts=nudity_prompts,
        hook_name=args.hook_name,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        device=torch.device(args.device),
        seed=args.seed,
    )
    no_nudity_images, no_nudity_acts_all = run_final_images_with_cache(
        pipe=pipe,
        prompts=no_nudity_prompts,
        hook_name=args.hook_name,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        device=torch.device(args.device),
        seed=args.seed,
    )

    timestep_idx = args.timestep_idx
    nudity_z = encode_cached_step(sae, nudity_acts_all[:, timestep_idx])
    no_nudity_z = encode_cached_step(sae, no_nudity_acts_all[:, timestep_idx])

    save_baselines("nudity", nudity_images, out_dir)
    save_baselines("no_nudity", no_nudity_images, out_dir)

    stats = []
    for feature_id in feature_idxs:
        stats.extend(save_feature_outputs(
            feature_id=feature_id,
            concept="nudity",
            prompts=nudity_prompts,
            images=nudity_images,
            z=nudity_z,
            out_root=out_dir,
            alpha=args.overlay_alpha,
            threshold=args.overlay_threshold,
            gamma=args.overlay_gamma,
        ))
        stats.extend(save_feature_outputs(
            feature_id=feature_id,
            concept="no_nudity",
            prompts=no_nudity_prompts,
            images=no_nudity_images,
            z=no_nudity_z,
            out_root=out_dir,
            alpha=args.overlay_alpha,
            threshold=args.overlay_threshold,
            gamma=args.overlay_gamma,
        ))

    return {
        "mode": "nudity",
        "feature_idxs": [int(x) for x in feature_idxs],
        "hook_name": args.hook_name,
        "num_samples_per_concept": int(args.num_samples),
        "num_inference_steps": int(args.num_inference_steps),
        "timestep_idx": int(args.timestep_idx),
        "seed": int(args.seed),
        "guidance_scale": float(args.guidance_scale),
        "nudity_prompts": nudity_prompts,
        "no_nudity_prompts": no_nudity_prompts,
        "overlay": {
            "alpha": float(args.overlay_alpha),
            "threshold": float(args.overlay_threshold),
            "gamma": float(args.overlay_gamma),
        },
        "stats": stats,
    }


def run_object_mode(args, pipe, sae, feature_idxs, out_dir):
    object_classes = parse_object_classes(args.object_classes)
    run_root = out_dir / args.feature_tag if args.feature_tag else out_dir
    run_root.mkdir(parents=True, exist_ok=True)

    stats = []
    prompts_by_object = {}
    for obj_idx, object_name in enumerate(object_classes):
        prompts = build_object_prompts(object_name, resolve_object_templates(args))
        prompts_by_object[object_name] = prompts
        concept_dir = run_root / safe_concept_dirname(object_name)
        concept_dir.mkdir(parents=True, exist_ok=True)

        images, acts_all = run_final_images_with_cache(
            pipe=pipe,
            prompts=prompts,
            hook_name=args.hook_name,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            device=torch.device(args.device),
            seed=args.seed + obj_idx * 100,
        )
        z = encode_cached_step(sae, acts_all[:, args.timestep_idx])
        save_baselines(object_name, images, concept_dir)

        for feature_id in feature_idxs:
            stats.extend(save_feature_outputs(
                feature_id=feature_id,
                concept=object_name,
                prompts=prompts,
                images=images,
                z=z,
                out_root=concept_dir,
                alpha=args.overlay_alpha,
                threshold=args.overlay_threshold,
                gamma=args.overlay_gamma,
            ))

    return {
        "mode": "object",
        "feature_tag": args.feature_tag,
        "feature_idxs": [int(x) for x in feature_idxs],
        "object_classes": object_classes,
        "num_template_prompts": int(args.num_template_prompts),
        "prompt_templates": resolve_object_templates(args),
        "prompts_by_object": prompts_by_object,
        "hook_name": args.hook_name,
        "num_inference_steps": int(args.num_inference_steps),
        "timestep_idx": int(args.timestep_idx),
        "seed": int(args.seed),
        "guidance_scale": float(args.guidance_scale),
        "overlay": {
            "alpha": float(args.overlay_alpha),
            "threshold": float(args.overlay_threshold),
            "gamma": float(args.overlay_gamma),
        },
        "stats": stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_idxs", required=True, help="Comma-separated SAE feature ids, e.g. 12,34,56.")
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--mode", choices=["nudity", "object"], default="nudity")
    parser.add_argument("--feature_tag", default="", help="Subfolder tag, e.g. snoopy for object ablations.")
    parser.add_argument(
        "--object_classes",
        default="",
        help="Comma-separated object names for object mode. Defaults to 5 cartoon objects.",
    )
    parser.add_argument(
        "--num_template_prompts",
        type=int,
        default=5,
        help="Use the first N imagenet templates in object mode.",
    )
    parser.add_argument(
        "--prompt_templates",
        default="",
        help='Custom imagenet-style templates separated by "|", e.g. "the cartoon {}.|a bright photo of a {}."',
    )
    parser.add_argument("--prompt_file", default="", help="Optional nudity prompt file. Defaults to 5 built-in prompts.")
    parser.add_argument("--no_nudity_prompt_file", default="")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--timestep_idx", type=int, default=-1, help="Cached denoising step index. -1 means final step.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overlay_alpha", type=float, default=0.55)
    parser.add_argument("--overlay_threshold", type=float, default=0.15)
    parser.add_argument("--overlay_gamma", type=float, default=1.8)
    args = parser.parse_args()

    feature_idxs = parse_int_list(args.feature_idxs)
    if not feature_idxs:
        raise ValueError("--feature_idxs must contain at least one feature id.")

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
    validate_feature_idxs(feature_idxs, sae.num_latents)

    if args.mode == "object":
        metadata = run_object_mode(args, pipe, sae, feature_idxs, out_dir)
        metadata_path = (out_dir / args.feature_tag / "metadata.json") if args.feature_tag else out_dir / "metadata.json"
    else:
        metadata = run_nudity_mode(args, pipe, sae, feature_idxs, out_dir)
        metadata_path = out_dir / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[OK] saved heatmaps to {metadata_path.parent}")


if __name__ == "__main__":
    main()

"""
Object heatmap example:

CUDA_VISIBLE_DEVICES=7 python Eval/heatmap_manual_feature_final.py \
  --mode object \
  --feature_tag snoopy \
  --feature_idxs 798,633,395,857,1004,145 \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --model_name /data/jiangman/model/stable-diffusion-v1-4 \
  --prompt_templates "the cartoon {}.|a bright photo of a {}.|a drawing of the {}." \
  --num_inference_steps 20 \
  --out_dir /data/jiangman/PEAK/ablation/heatmap \
  --seed 0 \
  --guidance_scale 7.5
"""
