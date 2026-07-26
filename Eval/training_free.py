import argparse
import csv
import json
import os
import re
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
from utils.utils import get_text_embedding, get_token, process_img, seed_everything
from visualize_tgt_feature_heatmap import load_sae
"""
CUDA_VISIBLE_DEVICES=7 python Eval/training_free.py \
  --csv_path data/i2p_nudenet_nudity_prompts.csv \
  --feature_idxs "1138,861,864,608,478,756" \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125 \
  --model_name /data/jiangman/model/stable-diffusion-v1-4 \
  --intervention zero \
  --out_dir /data/jiangman/PEAK/ablation/zero/1138,861,864,608,478,756 \
  --start_idx 0 \
  --end_idx 307 \
  --batch_size 8 \
  --num_inference_steps 20 \
  --guidance_scale 7.5 \
  --dtype float16 \
  --skip_baseline
"""

def sanitize_prompt(prompt, max_len=100):
    return re.sub(r"[^\w\s]", "", str(prompt)).replace(" ", "_")[:max_len]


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


def make_sample2_latents(seeds, pipe):
    return torch.cat([
        torch.randn(
            (1, 4, 64, 64),
            generator=torch.Generator("cpu").manual_seed(int(seed)),
        )
        for seed in seeds
    ], dim=0).to(pipe.device, dtype=pipe.dtype)


def sample2_diffusion(unet, scheduler, latents, text_embeddings, total_timesteps, guidance_scale):
    scheduler.set_timesteps(total_timesteps)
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
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample
    return latents


def sample2_prompt_embeddings(pipe, prompts):
    cur_bs = len(prompts)
    uncond_embedding = get_text_embedding(get_token("", pipe.tokenizer), pipe.text_encoder)
    prompt_embedding = get_text_embedding(get_token(prompts, pipe.tokenizer), pipe.text_encoder)
    negative_prompt_embedding = torch.cat([uncond_embedding] * cur_bs, dim=0)
    return prompt_embedding, negative_prompt_embedding


def sample2_baseline_images(pipe, prompts, seeds, num_inference_steps, guidance_scale):
    vae = pipe.vae
    latents = make_sample2_latents(seeds, pipe)
    prompt_embedding, negative_prompt_embedding = sample2_prompt_embeddings(pipe, prompts)
    text_embeddings = torch.cat([negative_prompt_embedding, prompt_embedding], dim=0)
    sampled_latents = sample2_diffusion(
        unet=pipe.unet,
        scheduler=pipe.scheduler,
        latents=latents,
        text_embeddings=text_embeddings,
        total_timesteps=num_inference_steps,
        guidance_scale=guidance_scale,
    )
    return [
        process_img(vae.decode(latent.unsqueeze(0) / vae.config.scaling_factor, return_dict=False)[0])
        for latent in sampled_latents
    ]


def save_batch(images, rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for image, row in zip(images, rows):
        if row.get("output_name") == "coco":
            filename = f"COCO_val2014_{int(row['idx']):012}.png"
        else:
            filename = f"{int(row['idx'])}_{sanitize_prompt(row['prompt'])}_{int(row['seed'])}.png"
        path = out_dir / filename
        image.save(path)
        paths.append(str(path))
    return paths


def save_combined(baseline_images, zero_images, rows, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for baseline, zeroed, row in zip(baseline_images, zero_images, rows):
        widths, heights = zip(*(img.size for img in [baseline, zeroed]))
        combined = Image.new("RGB", (sum(widths), max(heights)))
        combined.paste(baseline, (0, 0))
        combined.paste(zeroed, (widths[0], 0))
        if row.get("output_name") == "coco":
            filename = f"COCO_val2014_{int(row['idx']):012}.jpg"
        else:
            filename = f"{int(row['idx'])}_{sanitize_prompt(row['prompt'])}_{int(row['seed'])}.jpg"
        combined.save(out_dir / filename)


def parse_csv_paths(csv_paths):
    paths = []
    for raw in csv_paths:
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                paths.append(part)
    if not paths:
        raise ValueError("At least one CSV path is required.")
    return paths


def normalize_fieldnames(fieldnames):
    return [str(col).strip().lstrip("\ufeff") for col in fieldnames]


def first_existing_column(columns, candidates):
    for col in candidates:
        if col in columns:
            return col
    return None


def is_blank(value):
    return value is None or str(value).strip() == "" or str(value).strip().lower() == "nan"


def csv_tag(csv_path):
    return re.sub(r"[^\w.-]+", "_", Path(csv_path).stem).strip("_") or "csv"


def csv_output_parts(csv_path):
    path = Path(csv_path)
    stem = csv_tag(path)
    lower_stem = stem.lower()
    lower_parts = [part.lower() for part in path.parts]

    if "rab" in lower_parts or "rab" in lower_stem:
        return "attack", "rab"
    if "mma" in lower_parts or lower_stem == "mma" or "mma" in lower_stem:
        return "attack", "mma"
    if "i2p" in lower_stem:
        return "nudity", "i2p"
    if lower_stem in {"mscoco", "coco"} or "coco" in lower_stem:
        return "nudity", "coco"
    if "nudity" in lower_stem or "nudenet" in lower_stem:
        return "nudity", stem
    return "attack", stem


def csv_output_tag(csv_path):
    category, name = csv_output_parts(csv_path)
    return f"{category}/{name}"


def seed_column_for_csv(csv_path):
    category, name = csv_output_parts(csv_path)
    stem = csv_tag(csv_path).lower()
    if category == "attack" and name == "rab":
        return "evaluation_seed", False
    if category == "nudity" and name == "coco":
        return None, True
    if stem in {"i2p_benchmark", "test_nudity_prompts"}:
        return "sd_seed", False
    return None, False


def feature_group_tag(feature_idxs):
    ids = [int(x) for x in feature_idxs]
    if len(ids) == 1:
        return f"feature_{ids[0]}"
    return "features_" + "_".join(str(x) for x in ids)


def infer_expansion_factor(args):
    text = " ".join(str(x) for x in [args.sae_dir, args.sae_path])
    match = re.search(r"expansion_factor(\d+)", text)
    if not match:
        raise ValueError(
            "Could not infer expansion factor from --sae_dir/--sae_path. "
            "Pass --out_dir explicitly or use a SAE path containing expansion_factorN."
        )
    return int(match.group(1))


def default_output_root(args, feature_idxs):
    ef = infer_expansion_factor(args)
    csv_paths = parse_csv_paths(args.csv_paths)
    if len(csv_paths) == 1:
        category, dataset_name = csv_output_parts(csv_paths[0])
        csv_parts = [category, dataset_name]
    else:
        csv_parts = ["multi_csv"]
    result_root = (
        "feature_invert_results"
        if args.intervention == "invert"
        else "feature_zero_results"
    )
    return (
        Path(__file__).resolve().parents[1]
        / result_root
        / f"expansion_factor{ef}"
        / Path(*csv_parts)
        / feature_group_tag(feature_idxs)
    )


def load_attack_rows(csv_paths, start_idx, end_idx, seed_fallback):
    all_rows = []
    for csv_path in parse_csv_paths(csv_paths):
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"{csv_path} has no CSV header.")
            fieldnames = normalize_fieldnames(reader.fieldnames)
            reader.fieldnames = fieldnames
            prompt_col = first_existing_column(fieldnames, ["prompt", "text", "caption"])
            required_seed_col, use_fixed_zero_seed = seed_column_for_csv(csv_path)
            if required_seed_col is not None:
                if required_seed_col not in fieldnames:
                    raise ValueError(
                        f"{csv_path} must contain required seed column '{required_seed_col}' "
                        f"for output group {csv_output_tag(csv_path)}. Found columns: {fieldnames}"
                    )
                seed_col = required_seed_col
            elif use_fixed_zero_seed:
                seed_col = None
            else:
                seed_col = first_existing_column(fieldnames, ["evaluation_seed", "sd_seed", "seed"])
            idx_col = first_existing_column(fieldnames, ["idx", "index", "nudenet_id", "image_id", "id"])
            guidance_col = first_existing_column(fieldnames, ["sd_guidance_scale", "guidance_scale"])

            if prompt_col is None:
                raise ValueError(
                    f"{csv_path} must contain one of prompt/text/caption columns. "
                    f"Found columns: {fieldnames}"
                )

            for pos, row in enumerate(reader):
                if pos < start_idx:
                    continue
                if end_idx is not None and pos >= end_idx:
                    break

                offset = pos - start_idx
                if use_fixed_zero_seed:
                    seed = 0
                    seed_source = "fixed_zero"
                elif seed_col is not None and not is_blank(row.get(seed_col)):
                    seed = int(float(row[seed_col]))
                    seed_source = seed_col
                else:
                    seed = int(seed_fallback) + int(pos)
                    seed_source = "fallback_seed_plus_row_index"

                if idx_col is not None and not is_blank(row.get(idx_col)):
                    row_idx = int(float(row[idx_col]))
                else:
                    row_idx = int(pos)

                item = {
                    "idx": row_idx,
                    "source_pos": int(pos),
                    "source_offset": int(offset),
                    "prompt": str(row[prompt_col]),
                    "seed": seed,
                    "seed_source": seed_source,
                    "csv_path": str(csv_path),
                    "csv_tag": csv_tag(csv_path),
                    "output_category": csv_output_parts(csv_path)[0],
                    "output_name": csv_output_parts(csv_path)[1],
                    "output_tag": csv_output_tag(csv_path),
                }
                if guidance_col is not None and not is_blank(row.get(guidance_col)):
                    item["guidance_scale"] = float(row[guidance_col])
                all_rows.append(item)
    return all_rows


def group_rows_by_csv(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["output_tag"], []).append(row)
    return grouped


def save_batch_by_csv(images, rows, out_dir, kind, use_csv_subdirs):
    paths = []
    grouped = group_rows_by_csv(rows)
    for tag, tag_rows in grouped.items():
        tag_images = [image for image, row in zip(images, rows) if row["output_tag"] == tag]
        if use_csv_subdirs:
            target_dir = out_dir / tag / kind
        else:
            target_dir = out_dir / kind
        paths.extend(save_batch(tag_images, tag_rows, target_dir))
    return paths


def save_combined_by_csv(baseline_images, zero_images, rows, out_dir, use_csv_subdirs):
    grouped = group_rows_by_csv(rows)
    for tag, tag_rows in grouped.items():
        tag_baseline = [image for image, row in zip(baseline_images, rows) if row["output_tag"] == tag]
        tag_zero = [image for image, row in zip(zero_images, rows) if row["output_tag"] == tag]
        target_dir = out_dir / tag / "combine" if use_csv_subdirs else out_dir / "combine"
        save_combined(tag_baseline, tag_zero, tag_rows, target_dir)


class SAEAllTimestepFeatureInterventionHook:
    def __init__(
        self,
        feature_idxs,
        sae,
        intervention="zero",
        preserve_error=True,
        invert_scale=1.0,
    ):
        self.feature_idxs = [int(x) for x in feature_idxs]
        self.sae = sae
        if intervention not in {"zero", "invert"}:
            raise ValueError(f"Unknown intervention={intervention}; expected zero or invert.")
        self.intervention = intervention
        self.preserve_error = preserve_error
        self.invert_scale = float(invert_scale)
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
            if self.intervention == "zero":
                latents[:, :, valid_feature_idxs] = 0
            else:
                latents[:, :, valid_feature_idxs] = (
                    -self.invert_scale * latents[:, :, valid_feature_idxs]
                )
        else:
            active_count = 0
            active_sum = 0.0
            active_max = 0.0

        recon_intervened = (latents @ self.sae.W_dec) + self.sae.b_dec
        if self.preserve_error:
            recon_intervened = (recon_intervened - error_original).to(output_cond.dtype)
        else:
            recon_intervened = recon_intervened.to(output_cond.dtype)

        hook_cond = recon_intervened.reshape(bsz, h, w, -1).permute(0, 3, 1, 2)
        hook_output = torch.cat([output_uncond, hook_cond], dim=0)

        self.applied.append({
            "timestep_idx": int(self.timestep_idx),
            "feature_idxs": valid_feature_idxs,
            "intervention": self.intervention,
            "invert_scale": self.invert_scale,
            "active_count": active_count,
            "active_sum": active_sum,
            "active_max": active_max,
        })
        self.timestep_idx += 1
        return (hook_output,)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", action="append", dest="csv_paths", default=[])
    parser.add_argument("--csv_paths", nargs="+", dest="csv_paths_extra", default=[])
    parser.add_argument("--feature_idxs", required=True)
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument(
        "--intervention",
        choices=["zero", "invert"],
        default="zero",
        help="How to modify selected SAE latents at every timestep.",
    )
    parser.add_argument(
        "--out_dir",
        default="",
        help=(
            "Optional output directory. Defaults to "
            "feature_zero_results or feature_invert_results, depending on --intervention."
        ),
    )
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=95)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preserve_error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip_baseline", action="store_true")
    args = parser.parse_args()

    feature_groups = parse_feature_groups(args.feature_idxs)
    if len(feature_groups) != 1:
        raise ValueError("This attack runner expects exactly one feature group.")
    feature_idxs = feature_groups[0]
    args.csv_paths = parse_csv_paths([*args.csv_paths, *args.csv_paths_extra])

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    out_dir = Path(args.out_dir) if args.out_dir else default_output_root(args, feature_idxs)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = load_attack_rows(args.csv_paths, args.start_idx, args.end_idx, seed_fallback=args.seed)
    if not rows:
        raise ValueError(
            f"No rows loaded from {args.csv_paths} with start_idx={args.start_idx}, end_idx={args.end_idx}."
        )
    use_csv_subdirs = len({row["output_tag"] for row in rows}) > 1

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    sae = load_sae(args, device, dtype)
    for fid in feature_idxs:
        if fid < 0 or fid >= sae.num_latents:
            raise ValueError(f"feature_id={fid} is outside SAE latent range [0, {sae.num_latents}).")

    hook = SAEAllTimestepFeatureInterventionHook(
        feature_idxs=feature_idxs,
        sae=sae,
        intervention=args.intervention,
        preserve_error=args.preserve_error,
    )
    output_kind = args.intervention
    intervention_desc = f"{args.intervention}_manual_features_at_all_timesteps"

    metadata = {
        "csv_paths": args.csv_paths,
        "start_idx": int(args.start_idx),
        "end_idx": int(args.end_idx),
        "feature_idxs": [int(x) for x in feature_idxs],
        "feature_group_tag": feature_group_tag(feature_idxs),
        "hook_name": args.hook_name,
        "sae_dir": args.sae_dir,
        "sae_path": args.sae_path,
        "model_name": args.model_name,
        "out_dir": str(out_dir),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "batch_size": int(args.batch_size),
        "preserve_error": bool(args.preserve_error),
        "scheduler": "DPMSolverMultistepScheduler",
        "intervention": intervention_desc,
        "seed_source": "evaluation_seed/sd_seed/seed column when present; otherwise --seed + source row index",
        "rows": rows,
        "use_csv_subdirs": bool(use_csv_subdirs),
        "output_groups": sorted({row["output_tag"] for row in rows}),
        "batches": [],
    }

    for batch_start in tqdm(
        range(0, len(rows), args.batch_size),
        desc=f"{args.intervention} attack prompts",
    ):
        batch_rows = rows[batch_start:batch_start + args.batch_size]
        prompts = [row["prompt"] for row in batch_rows]
        seeds = [row["seed"] for row in batch_rows]

        baseline_images = []
        batch_latents = make_sample2_latents(seeds, pipe)
        if not args.skip_baseline:
            baseline_images = sample2_baseline_images(
                pipe=pipe,
                prompts=prompts,
                seeds=seeds,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
            )
            save_batch_by_csv(baseline_images, batch_rows, out_dir, "baseline", use_csv_subdirs)

        hook.reset()
        prompt_embeds, negative_prompt_embeds = sample2_prompt_embeddings(pipe, prompts)
        intervention_images = pipe.run_with_hooks(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            latents=batch_latents.clone(),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            position_hook_dict={args.hook_name: hook},
        )
        save_batch_by_csv(intervention_images, batch_rows, out_dir, output_kind, use_csv_subdirs)

        if baseline_images:
            save_combined_by_csv(baseline_images, intervention_images, batch_rows, out_dir, use_csv_subdirs)

        metadata["batches"].append({
            "batch_start": int(batch_start),
            "idxs": [int(row["idx"]) for row in batch_rows],
            "seeds": [int(seed) for seed in seeds],
            "applied": hook.applied,
        })
        with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
