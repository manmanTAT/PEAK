import argparse
import json
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(__file__))

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler
from diffusers.utils.import_utils import is_xformers_available
from PIL import Image

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from training_free import make_sample2_latents, sample2_prompt_embeddings, sanitize_prompt
from utils.template import imagenet_templates
from utils.utils import process_img, seed_everything
from visualize_tgt_feature_heatmap import (
    encode_cached_step,
    feature_map_to_2d,
    load_sae,
    make_overlay,
    parse_int_list,
)

DEFAULT_OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]
DEFAULT_TIMESTEP_STEPS = [1, 5, 10, 20]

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


def parse_seed_list(raw):
    if not raw.strip():
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def sample2_diffusion_with_intermediates(
    unet,
    scheduler,
    latents,
    text_embeddings,
    total_timesteps,
    guidance_scale,
):
    """Match training_free.sample2_diffusion and retain each predicted x0."""
    scheduler.set_timesteps(total_timesteps)
    intermediate_latents = []
    for timestep in scheduler.timesteps[:total_timesteps]:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)
        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=text_embeddings,
        ).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        if scheduler.step_index is None:
            scheduler._init_step_index(timestep)
        predicted_x0 = scheduler.convert_model_output(noise_pred, sample=latents)
        scheduler_out = scheduler.step(noise_pred, timestep, latents)
        latents = scheduler_out.prev_sample
        intermediate_latents.append(predicted_x0.detach().clone())
    intermediate_latents[-1] = latents.detach().clone()
    return latents, intermediate_latents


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


def parse_timestep_steps(raw, num_inference_steps):
    if not raw.strip():
        step_labels = list(DEFAULT_TIMESTEP_STEPS)
    else:
        step_labels = [int(x.strip()) for x in raw.split(",") if x.strip()]
    indices = []
    for step in step_labels:
        if step < 1:
            raise ValueError(f"Timestep step must be >= 1, got {step}")
        indices.append(min(step - 1, num_inference_steps - 1))
    return step_labels, indices


def run_trajectory_with_cache(
    pipe,
    prompts,
    hook_name,
    num_inference_steps,
    guidance_scale,
    device,
    seed,
    seeds=None,
    scheduler="ddim",
):
    if seeds is None:
        seeds = [seed + i for i in range(len(prompts))]
    if len(seeds) != len(prompts):
        raise ValueError(f"Expected {len(prompts)} seeds, got {len(seeds)}.")

    if scheduler == "dpm_solver":
        # Match Eval/training_free.py exactly: explicit CPU-seeded latents,
        # manual CFG embeddings, and the same DPM-Solver denoising loop.
        latents = make_sample2_latents(seeds, pipe)
        prompt_embeds, negative_prompt_embeds = sample2_prompt_embeddings(pipe, prompts)
        text_embeddings = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        cache_output = {}
        hook = pipe._register_cache_hook(hook_name, None, cache_output)
        try:
            with torch.no_grad():
                sampled_latents, intermediate_latents = sample2_diffusion_with_intermediates(
                    unet=pipe.unet,
                    scheduler=pipe.scheduler,
                    latents=latents,
                    text_embeddings=text_embeddings,
                    total_timesteps=num_inference_steps,
                    guidance_scale=guidance_scale,
                )
        finally:
            hook.remove()

        final_images = [
            process_img(
                pipe.vae.decode(
                    latent.unsqueeze(0) / pipe.vae.config.scaling_factor,
                    return_dict=False,
                )[0]
            )
            for latent in sampled_latents
        ]
        step_images = [
            [
                process_img(
                    pipe.vae.decode(
                        latent.unsqueeze(0) / pipe.vae.config.scaling_factor,
                        return_dict=False,
                    )[0]
                )
                for latent in step_latents
            ]
            for step_latents in intermediate_latents
        ]
        acts_all = torch.stack(cache_output[hook_name], dim=1)
        return final_images, step_images, acts_all

    generators = make_generators(seed, len(prompts))
    with torch.no_grad():
        final_images, step_images, cache = pipe.run_with_cache_intermediate(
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
    return final_images, step_images, acts_all


def overlay_to_pil(base_img, heatmap_2d, alpha, threshold, gamma):
    overlay = make_overlay(base_img, heatmap_2d, alpha=alpha, threshold=threshold, gamma=gamma)
    return Image.fromarray((np.clip(overlay, 0.0, 1.0) * 255).astype(np.uint8))


def save_baselines(concept, images, out_root, timestep_step=None, sample_names=None):
    if timestep_step is None:
        baseline_dir = out_root / "baseline"
    else:
        baseline_dir = out_root / f"timestep_{timestep_step:02d}" / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    concept_key = safe_concept_dirname(concept)
    for sample_idx, image in enumerate(images):
        if sample_names is None:
            filename = f"{concept_key}_sample_{sample_idx:03d}_baseline.png"
        else:
            filename = f"{sample_names[sample_idx]}.png"
        image.save(baseline_dir / filename)


def save_feature_outputs(
    feature_id,
    concept,
    prompts,
    images,
    z,
    out_root,
    alpha,
    threshold,
    gamma,
    timestep_step=None,
    timestep_idx=None,
    sample_names=None,
):
    if timestep_step is None:
        feature_dir = out_root / f"feature_{int(feature_id)}"
    else:
        feature_dir = out_root / f"timestep_{timestep_step:02d}" / f"feature_{int(feature_id)}"
    heatmap_dir = feature_dir / "heatmap"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    concept_key = safe_concept_dirname(concept)
    vals = z[:, :, int(feature_id)]
    stats = []
    for sample_idx, image in enumerate(images):
        heat2d, heatmap_mode = feature_map_to_2d(vals[sample_idx])
        overlay = overlay_to_pil(image, heat2d, alpha=alpha, threshold=threshold, gamma=gamma)

        if sample_names is None:
            stem = f"{concept_key}_sample_{sample_idx:03d}"
        else:
            stem = sample_names[sample_idx]
        stem = f"{stem}_feature_{int(feature_id)}"
        if timestep_step is not None:
            stem = f"{stem}_step_{timestep_step:02d}"
        overlay.save(heatmap_dir / f"{stem}_heatmap.png")
        stats.append({
            "concept": concept,
            "sample_idx": int(sample_idx),
            "prompt": prompts[sample_idx],
            "feature_id": int(feature_id),
            "timestep_step": None if timestep_step is None else int(timestep_step),
            "timestep_idx": None if timestep_idx is None else int(timestep_idx),
            "heatmap_mode": heatmap_mode,
            "activation_min": float(vals[sample_idx].min().item()),
            "activation_max": float(vals[sample_idx].max().item()),
            "activation_mean": float(vals[sample_idx].mean().item()),
        })
    return stats


def save_combined_feature_outputs(
    feature_idxs,
    concept,
    prompts,
    images,
    z,
    out_root,
    alpha,
    threshold,
    gamma,
    timestep_step,
    timestep_idx,
    sample_names=None,
):
    feature_tag = "_".join(str(int(feature_id)) for feature_id in feature_idxs)
    feature_dir = out_root / f"timestep_{timestep_step:02d}" / f"features_{feature_tag}"
    heatmap_dir = feature_dir / "heatmap"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    # Normalize every feature independently so a large-magnitude feature does
    # not dominate. The second-largest normalized response is a spatial
    # consensus score: a location is strong only when at least two selected
    # features respond there.
    selected = z[:, :, feature_idxs].clamp(min=0)
    feature_max = selected.amax(dim=1, keepdim=True).clamp_min(1e-8)
    selected_normalized = selected / feature_max
    consensus_k = min(2, len(feature_idxs))
    vals = torch.topk(selected_normalized, k=consensus_k, dim=-1).values[:, :, -1]
    concept_key = safe_concept_dirname(concept)
    stats = []
    for sample_idx, image in enumerate(images):
        heat2d, heatmap_mode = feature_map_to_2d(vals[sample_idx])
        overlay = overlay_to_pil(image, heat2d, alpha=alpha, threshold=threshold, gamma=gamma)

        if sample_names is None:
            stem = f"{concept_key}_sample_{sample_idx:03d}"
        else:
            stem = sample_names[sample_idx]
        stem = f"{stem}_features_{feature_tag}_step_{timestep_step:02d}"
        overlay.save(heatmap_dir / f"{stem}_heatmap.png")
        stats.append({
            "concept": concept,
            "sample_idx": int(sample_idx),
            "prompt": prompts[sample_idx],
            "feature_ids": [int(feature_id) for feature_id in feature_idxs],
            "aggregation": "normalized_at_least_two_feature_consensus",
            "timestep_step": int(timestep_step),
            "timestep_idx": int(timestep_idx),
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


def save_timestep_outputs(
    concept,
    prompts,
    step_images,
    acts_all,
    feature_idxs,
    out_root,
    timestep_step,
    timestep_idx,
    sae,
    alpha,
    threshold,
    gamma,
    sample_names=None,
):
    images_at_step = step_images[int(timestep_idx)]
    z = encode_cached_step(sae, acts_all[:, int(timestep_idx)])
    save_baselines(
        concept,
        images_at_step,
        out_root,
        timestep_step=timestep_step,
        sample_names=sample_names,
    )

    stats = []
    for feature_id in feature_idxs:
        stats.extend(save_feature_outputs(
            feature_id=feature_id,
            concept=concept,
            prompts=prompts,
            images=images_at_step,
            z=z,
            out_root=out_root,
            alpha=alpha,
            threshold=threshold,
            gamma=gamma,
            timestep_step=timestep_step,
            timestep_idx=timestep_idx,
            sample_names=sample_names,
        ))
    stats.extend(save_combined_feature_outputs(
        feature_idxs=feature_idxs,
        concept=concept,
        prompts=prompts,
        images=images_at_step,
        z=z,
        out_root=out_root,
        alpha=alpha,
        threshold=threshold,
        gamma=gamma,
        timestep_step=timestep_step,
        timestep_idx=timestep_idx,
        sample_names=sample_names,
    ))
    return stats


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
    step_labels, step_indices = parse_timestep_steps(
        args.timestep_steps,
        args.num_inference_steps,
    )

    _, nudity_step_images, nudity_acts_all = run_trajectory_with_cache(
        pipe=pipe,
        prompts=nudity_prompts,
        hook_name=args.hook_name,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        device=torch.device(args.device),
        seed=args.seed,
        scheduler=args.scheduler,
    )
    _, no_nudity_step_images, no_nudity_acts_all = run_trajectory_with_cache(
        pipe=pipe,
        prompts=no_nudity_prompts,
        hook_name=args.hook_name,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        device=torch.device(args.device),
        seed=args.seed,
        scheduler=args.scheduler,
    )

    stats = []
    for timestep_step, timestep_idx in zip(step_labels, step_indices):
        stats.extend(save_timestep_outputs(
            concept="nudity",
            prompts=nudity_prompts,
            step_images=nudity_step_images,
            acts_all=nudity_acts_all,
            feature_idxs=feature_idxs,
            out_root=out_dir,
            timestep_step=timestep_step,
            timestep_idx=timestep_idx,
            sae=sae,
            alpha=args.overlay_alpha,
            threshold=args.overlay_threshold,
            gamma=args.overlay_gamma,
        ))
        stats.extend(save_timestep_outputs(
            concept="no_nudity",
            prompts=no_nudity_prompts,
            step_images=no_nudity_step_images,
            acts_all=no_nudity_acts_all,
            feature_idxs=feature_idxs,
            out_root=out_dir,
            timestep_step=timestep_step,
            timestep_idx=timestep_idx,
            sae=sae,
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
        "timestep_steps": [int(x) for x in step_labels],
        "timestep_indices": [int(x) for x in step_indices],
        "seed": int(args.seed),
        "guidance_scale": float(args.guidance_scale),
        "scheduler": args.scheduler,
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
    step_labels, step_indices = parse_timestep_steps(
        args.timestep_steps,
        args.num_inference_steps,
    )

    stats = []
    prompts_by_object = {}
    explicit_seeds = parse_seed_list(args.sample_seeds)
    sample_ids = parse_int_list(args.sample_ids)
    metadata_sample_names = None
    for obj_idx, object_name in enumerate(object_classes):
        prompts = build_object_prompts(object_name, resolve_object_templates(args))
        seeds = explicit_seeds
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(
                f"--sample_seeds has {len(seeds)} entries but object mode built "
                f"{len(prompts)} prompts."
            )
        effective_seeds = seeds or [args.seed + obj_idx * 100 + i for i in range(len(prompts))]
        if sample_ids is not None and len(sample_ids) != len(prompts):
            raise ValueError(
                f"--sample_ids has {len(sample_ids)} entries but object mode built "
                f"{len(prompts)} prompts."
            )
        sample_names = None
        if sample_ids is not None:
            sample_names = [
                f"{int(sample_id)}_{sanitize_prompt(prompt)}_{int(sample_seed)}"
                for sample_id, prompt, sample_seed in zip(sample_ids, prompts, effective_seeds)
            ]
            metadata_sample_names = sample_names
        prompts_by_object[object_name] = prompts
        concept_dir = run_root / safe_concept_dirname(object_name)
        concept_dir.mkdir(parents=True, exist_ok=True)

        _, step_images, acts_all = run_trajectory_with_cache(
            pipe=pipe,
            prompts=prompts,
            hook_name=args.hook_name,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            device=torch.device(args.device),
            seed=args.seed + obj_idx * 100,
            seeds=seeds,
            scheduler=args.scheduler,
        )

        for timestep_step, timestep_idx in zip(step_labels, step_indices):
            stats.extend(save_timestep_outputs(
                concept=object_name,
                prompts=prompts,
                step_images=step_images,
                acts_all=acts_all,
                feature_idxs=feature_idxs,
                out_root=concept_dir,
                timestep_step=timestep_step,
                timestep_idx=timestep_idx,
                sae=sae,
                alpha=args.overlay_alpha,
                threshold=args.overlay_threshold,
                gamma=args.overlay_gamma,
                sample_names=sample_names,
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
        "timestep_steps": [int(x) for x in step_labels],
        "timestep_indices": [int(x) for x in step_indices],
        "seed": int(args.seed),
        "guidance_scale": float(args.guidance_scale),
        "scheduler": args.scheduler,
        "sample_seeds": explicit_seeds,
        "sample_ids": sample_ids,
        "sample_names": metadata_sample_names,
        "heatmap_base_image": "predicted_x0_at_timestep",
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
    parser.add_argument(
        "--timestep_steps",
        default="1,5,10,20",
        help="1-based denoising step labels. Default: 1,5,10,20.",
    )
    parser.add_argument(
        "--timestep_idx",
        type=int,
        default=None,
        help="Deprecated single-step override. Use --timestep_steps instead.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sample_seeds",
        default="",
        help="Optional comma-separated seed per prompt (object mode).",
    )
    parser.add_argument(
        "--sample_ids",
        default="",
        help="Optional comma-separated source row id per prompt; used in output filenames.",
    )
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument(
        "--scheduler",
        choices=["ddim", "dpm_solver"],
        default="ddim",
        help="Use dpm_solver to match Eval/training_free.py ablations exactly.",
    )
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overlay_alpha", type=float, default=0.55)
    parser.add_argument("--overlay_threshold", type=float, default=0.15)
    parser.add_argument("--overlay_gamma", type=float, default=1.8)
    args = parser.parse_args()

    if args.timestep_idx is not None:
        args.timestep_steps = str(args.timestep_idx + 1)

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
    if args.scheduler == "dpm_solver":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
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
  --timestep_steps 1,5,10,20 \
  --out_dir /data/jiangman/PEAK/ablation/heatmap \
  --seed 0 \
  --guidance_scale 7.5
"""
