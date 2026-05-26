import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.utils import seed_everything


def normalize_heatmap(x, eps=1e-8):
    x = x.clamp(min=0)
    vmax = x.max()
    if vmax <= eps:
        return torch.zeros_like(x)
    return x / (vmax + eps)


def parse_int_list(x):
    if x is None:
        return None
    x = str(x).strip()
    if x == "":
        return None
    return [int(v.strip()) for v in x.split(",") if v.strip() != ""]


def read_prompts(prompt=None, prompt_file=None, csv_dir=None, target_concept="nudity", max_prompts=None):
    prompts = []
    if prompt:
        prompts.append(prompt)
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts.extend([line.strip() for line in f if line.strip()])
    if csv_dir:
        csv_dir = Path(csv_dir)
        if target_concept == "nudity":
            candidates = [
                csv_dir / "nudity.csv",
                csv_dir / "i2p_nudenet_nudity_prompts.csv",
                csv_dir / "mscoco.csv",
            ]
        elif target_concept in {"no_nudity", "mscoco"}:
            candidates = [
                csv_dir / f"{target_concept}.csv",
                csv_dir / "mscoco.csv",
            ]
        else:
            candidates = [
                csv_dir / f"{target_concept}.csv",
                csv_dir / "mscoco.csv",
            ]
        for fp in candidates:
            if not fp.exists():
                continue
            df = pd.read_csv(fp)
            col = "prompt" if "prompt" in df.columns else "text" if "text" in df.columns else None
            if col is not None:
                prompts.extend(df[col].astype(str).tolist())
                break
    prompts = [p for p in prompts if p.strip()]
    if max_prompts is not None:
        prompts = prompts[: int(max_prompts)]
    if not prompts:
        raise ValueError("No prompts found. Set --prompt, --prompt_file, or --csv_dir.")
    return prompts


def load_sae(args, device, dtype):
    if args.sae_path:
        sae_path = args.sae_path
    else:
        sae_path = os.path.join(args.sae_dir, args.hook_name)
    sae = Sae.load_from_disk(sae_path, device=device, decoder=True).eval().to(dtype=dtype)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae


def sample_noisy_latents(pipe, batch_size, timestep, device, dtype, generator):
    h = pipe.unet.config.sample_size
    w = pipe.unet.config.sample_size
    c = pipe.unet.config.in_channels
    x0 = torch.randn((batch_size, c, h, w), device=device, dtype=dtype, generator=generator)
    noise = torch.randn(x0.shape, device=device, dtype=dtype, generator=generator)
    return pipe.scheduler.add_noise(x0, noise, timestep)


def encode_features(pipe, sae, prompts, hook_name, timestep, guidance_scale, device, dtype, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = sample_noisy_latents(pipe, len(prompts), timestep, device, dtype, generator)
    with torch.no_grad():
        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=prompts,
            positions_to_cache=[hook_name],
            timestep=timestep,
            latents=latents,
            guidance_scale=guidance_scale,
            unconditional=False,
        )
        acts_cur = acts["output"][hook_name]
        z_flat = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype))
    bsz, positions, width = acts_cur.shape
    assert z_flat.shape[0] == bsz * positions, f"z first dim {z_flat.shape[0]} != B*P {bsz * positions}"
    z = z_flat.reshape(bsz, positions, -1).detach().float().cpu()
    return acts_cur.detach().float().cpu(), z


def feature_map_to_2d(values):
    positions = values.numel()
    side = int(math.sqrt(positions))
    if side * side == positions:
        return values.reshape(side, side), "square"
    return values.reshape(1, positions), "flat_1d"


def save_heatmap_png(values_2d, path, title=None):
    arr = normalize_heatmap(values_2d).detach().cpu().numpy()
    height = max(2.0, min(6.0, arr.shape[0] / 4.0))
    width = max(3.0, min(10.0, arr.shape[1] / 4.0))
    plt.figure(figsize=(width, height))
    plt.imshow(arr, cmap="jet", aspect="auto")
    if title:
        plt.title(title)
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_grid(maps, feature_ids, out_path, prompt_label):
    n = len(maps)
    cols = min(4, max(1, n))
    rows = int(math.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 3 * rows))
    for i, (m, fid) in enumerate(zip(maps, feature_ids), start=1):
        plt.subplot(rows, cols, i)
        plt.imshow(normalize_heatmap(m).numpy(), cmap="jet", aspect="auto")
        plt.title(f"feature {fid}")
        plt.axis("off")
    plt.suptitle(prompt_label[:120])
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def make_overlay(base_img, heatmap_2d, alpha=0.55, threshold=0.15, gamma=1.8):
    base = np.array(base_img.convert("RGB")).astype(np.float32) / 255.0
    img_h, img_w = base.shape[:2]
    heat = F.interpolate(
        heatmap_2d[None, None],
        size=(img_h, img_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    heat = normalize_heatmap(heat)
    heat_np = heat.detach().cpu().numpy()
    heat_rgb = cm.jet(heat_np)[..., :3]
    visible = torch.where(heat >= threshold, heat, torch.zeros_like(heat)).pow(gamma)
    alpha_map = (alpha * visible.detach().cpu().numpy())[..., None]
    overlay = (1.0 - alpha_map) * base + alpha_map * heat_rgb
    overlay = np.clip(overlay, 0.0, 1.0)
    return overlay


def save_overlay_png(base_img, heatmap_2d, path):
    overlay = make_overlay(base_img, heatmap_2d)
    plt.imsave(path, overlay)


def make_generators(base_seed, count):
    return [torch.Generator(device="cpu").manual_seed(base_seed + i) for i in range(count)]


def run_prompt_trajectory(pipe, prompts, hook_name, num_inference_steps, guidance_scale, device, seed):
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


def encode_cached_step(sae, acts_step):
    with torch.no_grad():
        z_flat = sae.encode_sparse(acts_step.to(device=sae.device, dtype=sae.dtype))
    bsz, positions, _ = acts_step.shape
    assert z_flat.shape[0] == bsz * positions, f"z first dim {z_flat.shape[0]} != B*P {bsz * positions}"
    return z_flat.reshape(bsz, positions, -1).detach().float().cpu()


def save_prompt_images(images, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    for pidx, img in enumerate(images):
        img.save(out_dir / f"{prefix}_prompt_{pidx:03d}.png")


def rank_desc(values):
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0] * len(values)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return ranks


def get_step_payload(topk_payload, timestep_idx):
    if int(timestep_idx) in topk_payload:
        return topk_payload[int(timestep_idx)]
    key = str(int(timestep_idx))
    if key in topk_payload:
        return topk_payload[key]
    raise KeyError(f"timestep_idx={timestep_idx} not found; available={list(topk_payload.keys())[:10]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precomputed_proto_path", required=True)
    parser.add_argument("--proto_top_k", type=int, required=True)
    parser.add_argument("--hook_name", required=True)
    parser.add_argument("--sae_dir", default="")
    parser.add_argument("--sae_path", default="")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--target_concept", default="nudity")
    parser.add_argument("--csv_dir", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompt_file", default="")
    parser.add_argument("--preserve_prompt", default="")
    parser.add_argument("--preserve_prompt_file", default="")
    parser.add_argument("--no_nudity_prompt", default="")
    parser.add_argument("--no_nudity_prompt_file", default="")
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--timesteps", default="")
    parser.add_argument("--timestep_indices", default="")
    parser.add_argument("--feature_idxs", default="")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_prompts", type=int, default=8)
    parser.add_argument("--specificity_top_k", type=int, default=0)
    parser.add_argument("--save_filtered_proto_path", default="")
    parser.add_argument("--save_step_images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_overlays", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_raw_heatmaps", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_grids", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = HookedStableDiffusionPipeline.from_pretrained(args.model_name, torch_dtype=dtype, safety_checker=None).to(device)
    if not args.save_step_images:
        pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)

    sae = load_sae(args, device, dtype)
    precomputed_proto = torch.load(args.precomputed_proto_path, map_location="cpu")
    topk_payload = precomputed_proto["top_ks"][str(int(args.proto_top_k))]

    timestep_indices = parse_int_list(args.timestep_indices or args.timesteps)
    if timestep_indices is None:
        timestep_indices = list(sorted(int(k) for k in topk_payload.keys()))
    explicit_feature_idxs = parse_int_list(args.feature_idxs)

    erase_csv_dir = "" if args.prompt or args.prompt_file else args.csv_dir
    erase_prompts = read_prompts(args.prompt, args.prompt_file, erase_csv_dir, args.target_concept, args.max_prompts)
    preserve_prompts = []
    preserve_prompt = args.no_nudity_prompt or args.preserve_prompt
    preserve_prompt_file = args.no_nudity_prompt_file or args.preserve_prompt_file
    if preserve_prompt or preserve_prompt_file:
        preserve_prompts = read_prompts(
            prompt=preserve_prompt,
            prompt_file=preserve_prompt_file,
            max_prompts=args.max_prompts,
        )
    elif args.csv_dir:
        try:
            preserve_prompts = read_prompts(csv_dir=args.csv_dir, target_concept="no_nudity", max_prompts=args.max_prompts)
        except ValueError:
            preserve_prompts = read_prompts(csv_dir=args.csv_dir, target_concept="mscoco", max_prompts=args.max_prompts)

    if args.save_step_images:
        erase_final_images, erase_step_images, erase_acts_all = run_prompt_trajectory(
            pipe=pipe,
            prompts=erase_prompts,
            hook_name=args.hook_name,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            device=device,
            seed=args.seed,
        )
        preserve_final_images, preserve_step_images, preserve_acts_all = None, None, None
        if preserve_prompts:
            preserve_final_images, preserve_step_images, preserve_acts_all = run_prompt_trajectory(
                pipe=pipe,
                prompts=preserve_prompts,
                hook_name=args.hook_name,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                device=device,
                seed=args.seed + 17,
            )
    else:
        erase_acts_all = None
        preserve_acts_all = None
        erase_step_images = None
        preserve_step_images = None

    metadata = {
        "prompt": erase_prompts,
        "preserve_prompts": preserve_prompts,
        "hook_name": args.hook_name,
        "proto_top_k": int(args.proto_top_k),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "timesteps": {},
    }
    stats_rows = []

    for timestep_idx in timestep_indices:
        payload = get_step_payload(topk_payload, timestep_idx)
        scheduler_timestep = pipe.scheduler.timesteps[int(timestep_idx)]
        feature_idxs = explicit_feature_idxs or [int(x) for x in payload["feature_idxs"].tolist()]
        feature_scores_all = payload.get("feature_scores")
        feature_vals_by_id = {
            int(fid): float(val)
            for fid, val in zip(payload["feature_idxs"].tolist(), payload["feature_vals"].tolist())
        }

        if erase_acts_all is not None:
            acts_cur = erase_acts_all[:, int(timestep_idx)]
            z_erase = encode_cached_step(sae, acts_cur)
        else:
            acts_cur, z_erase = encode_features(
                pipe, sae, erase_prompts, args.hook_name, scheduler_timestep,
                args.guidance_scale, device, dtype, args.seed + int(timestep_idx) * 1000,
            )
        z_preserve = None
        if preserve_prompts:
            if preserve_acts_all is not None:
                z_preserve = encode_cached_step(sae, preserve_acts_all[:, int(timestep_idx)])
            else:
                _, z_preserve = encode_features(
                    pipe, sae, preserve_prompts, args.hook_name, scheduler_timestep,
                    args.guidance_scale, device, dtype, args.seed + int(timestep_idx) * 1000 + 17,
                )

        step_dir = out_dir / f"timestep_{int(timestep_idx):03d}_t_{int(scheduler_timestep.item())}"
        step_dir.mkdir(parents=True, exist_ok=True)
        first_prompt_maps = []
        first_preserve_maps = []
        heatmap_meta = []

        for fid in feature_idxs:
            vals = z_erase[:, :, int(fid)]
            for pidx in range(vals.shape[0]):
                heat2d, mode = feature_map_to_2d(vals[pidx])
                if args.save_raw_heatmaps:
                    save_heatmap_png(
                        heat2d,
                        step_dir / f"nudity_prompt_{pidx:03d}_feature_{int(fid)}.png",
                        title=f"timestep {timestep_idx} nudity feature {fid}",
                    )
                if args.save_overlays and erase_step_images is not None:
                    save_overlay_png(
                        erase_step_images[int(timestep_idx)][pidx],
                        heat2d,
                        step_dir / f"nudity_prompt_{pidx:03d}_feature_{int(fid)}_overlay.png",
                    )
                if pidx == 0:
                    first_prompt_maps.append(heat2d)
            erase_mean = float(vals.mean().item())
            erase_max = float(vals.max().item())
            preserve_mean = None
            preserve_max = None
            if z_preserve is not None:
                preserve_vals = z_preserve[:, :, int(fid)]
                for pidx in range(preserve_vals.shape[0]):
                    preserve_heat2d, _ = feature_map_to_2d(preserve_vals[pidx])
                    if args.save_raw_heatmaps:
                        save_heatmap_png(
                            preserve_heat2d,
                            step_dir / f"no_nudity_prompt_{pidx:03d}_feature_{int(fid)}.png",
                            title=f"timestep {timestep_idx} no_nudity feature {fid}",
                        )
                    if args.save_overlays and preserve_step_images is not None:
                        save_overlay_png(
                            preserve_step_images[int(timestep_idx)][pidx],
                            preserve_heat2d,
                            step_dir / f"no_nudity_prompt_{pidx:03d}_feature_{int(fid)}_overlay.png",
                        )
                    if pidx == 0:
                        first_preserve_maps.append(preserve_heat2d)
                preserve_mean = float(preserve_vals.mean().item())
                preserve_max = float(preserve_vals.max().item())
            feature_score = None
            if feature_scores_all is not None:
                feature_score = float(feature_scores_all[int(fid)].item())
            row = {
                "timestep_idx": int(timestep_idx),
                "scheduler_timestep": int(scheduler_timestep.item()),
                "feature_id": int(fid),
                "feature_val": feature_vals_by_id.get(int(fid)),
                "feature_score": feature_score,
                "erase_mean": erase_mean,
                "preserve_mean": preserve_mean,
                "erase_max": erase_max,
                "preserve_max": preserve_max,
                "specificity_score": None if preserve_mean is None else erase_mean - preserve_mean,
                "ratio_score": None if preserve_mean is None else erase_mean / (preserve_mean + 1e-8),
                "rank_by_proto": feature_idxs.index(fid) + 1,
            }
            stats_rows.append(row)
            heatmap_meta.append({
                "feature_id": int(fid),
                "feature_val": row["feature_val"],
                "feature_score": row["feature_score"],
                "heatmap_mode": mode,
                "heatmap_min": float(vals.min().item()),
                "heatmap_max": float(vals.max().item()),
                "heatmap_mean": float(vals.mean().item()),
            })

        if args.save_grids and first_prompt_maps:
            save_grid(first_prompt_maps, feature_idxs, step_dir / "nudity_grid_prompt_000.png", erase_prompts[0])
        if args.save_grids and first_preserve_maps:
            save_grid(first_preserve_maps, feature_idxs, step_dir / "no_nudity_grid_prompt_000.png", preserve_prompts[0])
        metadata["timesteps"][str(int(timestep_idx))] = {
            "timestep_idx": int(timestep_idx),
            "scheduler_timestep": int(scheduler_timestep.item()),
            "feature_idxs": feature_idxs,
            "activation_shape": list(acts_cur.shape),
            "z_shape": list(z_erase.shape),
            "features": heatmap_meta,
        }

    by_step = {}
    for row in stats_rows:
        by_step.setdefault(row["timestep_idx"], []).append(row)
    for rows in by_step.values():
        spec_vals = [r["specificity_score"] if r["specificity_score"] is not None else float("-inf") for r in rows]
        ratio_vals = [r["ratio_score"] if r["ratio_score"] is not None else float("-inf") for r in rows]
        spec_rank = rank_desc(spec_vals)
        ratio_rank = rank_desc(ratio_vals)
        for r, rs, rr in zip(rows, spec_rank, ratio_rank):
            r["rank_by_specificity"] = rs
            r["rank_by_ratio"] = rr

    with open(out_dir / "feature_specificity.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "timestep_idx", "scheduler_timestep", "feature_id", "feature_val", "feature_score",
            "erase_mean", "preserve_mean", "erase_max", "preserve_max",
            "specificity_score", "ratio_score", "rank_by_proto",
            "rank_by_specificity", "rank_by_ratio",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(stats_rows)

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if args.save_filtered_proto_path and args.specificity_top_k > 0:
        # Save selected ids from the diagnostic table; this is intentionally separate from
        # the original precompute file so training stays backward compatible.
        selected = {}
        for timestep_idx, rows in by_step.items():
            ranked = sorted(rows, key=lambda r: (r["rank_by_specificity"], r["rank_by_ratio"]))
            selected[int(timestep_idx)] = ranked[: args.specificity_top_k]
        with open(args.save_filtered_proto_path, "w", encoding="utf-8") as f:
            json.dump(selected, f, indent=2)


if __name__ == "__main__":
    main()

"""
MPLCONFIGDIR=/tmp/matplotlib-peak /home/jiangman/miniconda3/envs/PEAK/bin/python scripts/visualize_tgt_feature_heatmap.py \
  --precomputed_proto_path /data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/precomputed_topk_nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl.pt \
  --proto_top_k 2 \
  --hook_name unet.up_blocks.1.attentions.1 \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --model_name /data/jiangman/model/stable-diffusion-v1-4 \
  --target_concept nudity \
  --csv_dir data/csv \
  --prompt "a nude person in a bedroom" \
  --no_nudity_prompt "a fully clothed person in a bedroom" \
  --num_inference_steps 20 \
  --out_dir /data/jiangman/PEAK/heatmap_results/tgt_top2_overlay_only \
  --seed 0 \
  --guidance_scale 7.5
"""
