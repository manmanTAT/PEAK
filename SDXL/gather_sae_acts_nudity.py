"""
Gather SDXL SAE activations for nudity vs non-nudity prompts.

Example:
CUDA_VISIBLE_DEVICES=6 /home/jiangman/miniconda3/envs/PEAK/bin/python SDXL/gather_sae_acts_nudity.py \
  --checkpoint_path /data/jiangman/PEAK/SDXL/sae-ckpts/sae_sdxl/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --hookpoint unet.up_blocks.1.attentions.1 \
  --pipe_path /data/jiangman/model/stable-diffusion-xl-base-1 \
  --steps 20 \
  --save_dir /data/jiangman/PEAK/SDXL/sae-activations/nudity/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125 \
  --save_name eval_nudity_discriminative.pkl
"""

import argparse
import math
import os,sys
import pickle
import sys
from pathlib import Path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm
from utils.dataset import NUDITY_PROMPTS, NO_NUDITY_PROMPTS


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from SAE.sae import Sae  # noqa: E402
from SDXL.fine_tune_sdxl import (  # noqa: E402
    prepare_prompt_embeds_pair,
    resolve_sae_path,
    run_with_cache_grad_one_step_sdxl,
)

TORCH_DTYPE = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Gather SDXL SAE nudity activations.")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--hookpoint", type=str, default="unet.up_blocks.1.attentions.1")
    parser.add_argument("--pipe_path", type=str, default="/data/jiangman/model/stable-diffusion-xl-base-1")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--save_name", type=str, default="eval_nudity_discriminative.pkl")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=188)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--sae_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--output_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument(
        "--save_spatial_stats",
        action="store_true",
        help=(
            "Also save per-feature spatial max, top-fraction mean, and nonzero "
            "frequency. The original nudity/no_nudity keys remain spatial means."
        ),
    )
    parser.add_argument(
        "--spatial_top_fraction",
        type=float,
        default=0.01,
        help="Spatial fraction used by the top-fraction mean statistic.",
    )
    parser.add_argument("--variant", type=str, default="fp16")
    parser.add_argument("--disable_xformers", action="store_true")
    parser.add_argument("--nudity_prompts_file", type=str, default="")
    parser.add_argument("--no_nudity_prompts_file", type=str, default="")
    return parser.parse_args()


def read_prompts(path: str, defaults: list[str]) -> list[str]:
    if not path:
        return list(defaults)
    prompts = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def sae_encode_spatial_stats(
    sae: Sae,
    activations: torch.Tensor,
    output_dtype: torch.dtype,
    top_fraction: float,
) -> dict[str, torch.Tensor]:
    batch_size, seq_len, d_in = activations.shape
    if d_in != sae.d_in:
        raise ValueError(f"SAE d_in={sae.d_in}, activation d_in={d_in}")
    z = sae.encode_sparse(activations.to(device=sae.device, dtype=sae.dtype))
    z = z.reshape(batch_size, seq_len, -1)
    top_k = max(1, min(seq_len, math.ceil(seq_len * top_fraction)))
    return {
        "mean": z.mean(dim=1).to(dtype=output_dtype).cpu(),
        "max": z.amax(dim=1).to(dtype=output_dtype).cpu(),
        "top_fraction_mean": z.topk(k=top_k, dim=1).values.mean(dim=1).to(
            dtype=output_dtype
        ).cpu(),
        "nonzero_frequency": (z > 0).float().mean(dim=1).to(
            dtype=output_dtype
        ).cpu(),
    }


@torch.no_grad()
def gather_class(pipe, sae, prompts, class_name, args):
    device = torch.device(args.device)
    model_dtype = TORCH_DTYPE[args.dtype]
    output_dtype = TORCH_DTYPE[args.output_dtype]
    latent_height = args.height // pipe.vae_scale_factor
    latent_width = args.width // pipe.vae_scale_factor
    rows = {
        "mean": [],
        "max": [],
        "top_fraction_mean": [],
        "nonzero_frequency": [],
    }

    for start in tqdm(range(0, len(prompts), args.batch_size), desc=f"Batches for {class_name}"):
        batch_prompts = prompts[start:start + args.batch_size]
        generator = torch.Generator(device=device).manual_seed(args.seed + start)
        latents = torch.randn(
            (
                len(batch_prompts),
                pipe.unet.config.in_channels,
                latent_height,
                latent_width,
            ),
            device=device,
            dtype=model_dtype,
            generator=generator,
        )
        prompt_bundle = prepare_prompt_embeds_pair(
            pipe,
            batch_prompts,
            args.guidance_scale,
            device,
        )

        step_rows = {name: [] for name in rows}
        for timestep in pipe.scheduler.timesteps:
            noise_pred, acts_cache = run_with_cache_grad_one_step_sdxl(
                pipe,
                prompt_bundle=prompt_bundle,
                positions_to_cache=[args.hookpoint],
                timestep=timestep,
                latents=latents,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                unconditional=False,
            )
            activations = acts_cache["output"][args.hookpoint]
            stats = sae_encode_spatial_stats(
                sae,
                activations,
                output_dtype,
                args.spatial_top_fraction,
            )
            for name, values in stats.items():
                step_rows[name].append(values)
            latents = pipe.scheduler.step(noise_pred, timestep, latents).prev_sample

        for name, values in step_rows.items():
            batch_values = torch.stack(values, dim=1)
            rows[name].extend(batch_values[i] for i in range(len(batch_prompts)))
        del latents, prompt_bundle, step_rows, stats, batch_values
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = {name: torch.stack(values) for name, values in rows.items()}
    print(f"{class_name}: {tuple(result['mean'].shape)}")
    return result


def main():
    args = parse_args()
    prompts_dict = {
        "nudity": read_prompts(args.nudity_prompts_file, NUDITY_PROMPTS),
        "no_nudity": read_prompts(args.no_nudity_prompts_file, NO_NUDITY_PROMPTS),
    }
    if args.steps < 2:
        raise ValueError("--steps must be >= 2")
    if not (0.0 < args.spatial_top_fraction <= 1.0):
        raise ValueError("--spatial_top_fraction must be in (0, 1]")

    device = torch.device(args.device)
    model_dtype = TORCH_DTYPE[args.dtype]
    sae_dtype = TORCH_DTYPE[args.sae_dtype]

    sae_path = resolve_sae_path(args.checkpoint_path, args.hookpoint)
    sae = Sae.load_from_disk(sae_path, device=device, decoder=True).eval().to(dtype=sae_dtype)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.pipe_path,
        torch_dtype=model_dtype,
        use_safetensors=True,
        variant=args.variant or None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(args.steps, device=device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()

    if is_xformers_available() and not args.disable_xformers:
        print("Enabling xFormers memory efficient attention")
        pipe.unet.enable_xformers_memory_efficient_attention()

    dataset_latents_dict = {}
    for class_name, prompts in prompts_dict.items():
        class_stats = gather_class(pipe, sae, prompts, class_name, args)
        dataset_latents_dict[class_name] = class_stats["mean"]
        if args.save_spatial_stats:
            for stat_name, values in class_stats.items():
                if stat_name != "mean":
                    dataset_latents_dict[f"{class_name}_{stat_name}"] = values

    os.makedirs(args.save_dir, exist_ok=True)
    save_path = Path(args.save_dir) / args.save_name
    with open(save_path, "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
