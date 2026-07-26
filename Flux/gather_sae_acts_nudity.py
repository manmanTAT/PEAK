"""
Gather FLUX SAE activations for nudity vs non-nudity prompts.

Nudity / no_nudity prompts are paired by index (same scene, clothed vs nude).
Saved pkl includes spatial stats, step weights, and per-pair positive excess activations.
The default per-token PatchTopK matches SD1.4 and FLUX fine-tuning.

Example:
CUDA_VISIBLE_DEVICES=4 /home/jiangman/miniconda3/envs/PEAK/bin/python Flux/gather_sae_acts_nudity.py \
  --checkpoint_path /data/jiangman/PEAK/FLUX/sae-ckpts/sae_flux/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125/step-00110000 \
  --hookpoint transformer.transformer_blocks.11 \
  --pipe_path /data/jiangman/model/FLUX.1-dev \
  --steps 20 \
  --save_dir /data/jiangman/PEAK/FLUX/sae-activations/nudity_spatial/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125 \
  --save_name eval_nudity_discriminative_v2.pkl
"""

import argparse
import json
import os
import pickle
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from utils.dataset import NUDITY_PROMPTS, NO_NUDITY_PROMPTS

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from Flux.sae_codec import SaeEncoder

TORCH_DTYPE = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Gather FLUX SAE nudity activations.")
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--hookpoint", default="transformer.transformer_blocks.11")
    parser.add_argument("--pipe_path", type=str, default="/data/jiangman/model/FLUX.1-dev")
    parser.add_argument("--save_dir", type=Path, required=True)
    parser.add_argument("--save_name", type=str, default="eval_nudity_discriminative.pkl")
    parser.add_argument(
        "--collection_logic",
        choices=["sd", "paired_spatial"],
        default="sd",
        help="sd reproduces scripts/gather_sae_acts_nudity.py (default).",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument(
        "--prompt_cache_batch_size",
        type=int,
        default=8,
        help="Batch size while caching CLIP/T5 prompt embeddings once.",
    )
    parser.add_argument("--seed", type=int, default=188)
    parser.add_argument(
        "--num_seeds",
        type=int,
        default=3,
        help="Number of matched noise seeds per prompt pair (default: 3).",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cpu_offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offload inactive pipeline components to CPU (default: true).",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float16")
    parser.add_argument("--sae_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--output_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument(
        "--sparsity_mode",
        choices=["patch_topk", "batch_topk", "sample_topk", "checkpoint"],
        default="patch_topk",
        help="SAE selection rule. patch_topk matches SD1.4/FLUX fine-tuning (default).",
    )
    parser.add_argument("--nudity_prompts_file", type=Path, default=None)
    parser.add_argument("--no_nudity_prompts_file", type=Path, default=None)
    parser.add_argument(
        "--max_prompt_pairs",
        type=int,
        default=0,
        help="Optional paired-prompt cap for smoke tests (0 = all pairs).",
    )
    parser.add_argument("--save_spatial_stats", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--spatial_topk_tokens", type=int, default=16)
    parser.add_argument(
        "--step_weight_mode",
        choices=["uniform", "linear", "exp", "late"],
        default="linear",
        help="Emphasize late denoising steps where semantic content forms.",
    )
    parser.add_argument(
        "--late_step_start",
        type=int,
        default=10,
        help="First step index (0-based) for 'late' weighting / late-only stats.",
    )
    return parser.parse_args()


def read_prompts(path: Path | None, defaults: list[str]) -> list[str]:
    if path is None:
        return list(defaults)
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [prompt for prompt in prompts if prompt]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def locate(root: Any, path: str):
    obj = root
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def flux_image_seq_len(height: int, width: int, vae_scale_factor: int) -> int:
    return (height // (vae_scale_factor * 2)) * (width // (vae_scale_factor * 2))


def image_hidden_from_output(output: Any, image_seq_len: int) -> torch.Tensor:
    if isinstance(output, tuple):
        if len(output) < 2:
            raise ValueError(f"Expected tuple length >= 2, got {len(output)}")
        output = output[1]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected tensor or tuple output, got {type(output)}")
    if output.ndim != 3:
        raise ValueError(f"Expected [B, seq, C] activation, got {tuple(output.shape)}")
    if output.shape[1] < image_seq_len:
        raise ValueError(f"Cannot extract {image_seq_len} image tokens from {tuple(output.shape)}")
    if output.shape[1] > image_seq_len:
        output = output[:, -image_seq_len:, :]
    return output


def batches(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def build_step_weights(num_steps: int, mode: str, late_step_start: int) -> torch.Tensor:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    late_step_start = max(0, min(int(late_step_start), num_steps - 1))
    t = torch.arange(num_steps, dtype=torch.float32)
    if mode == "uniform":
        weights = torch.ones(num_steps, dtype=torch.float32)
    elif mode == "linear":
        weights = t + 1.0
    elif mode == "exp":
        weights = torch.exp((t - (num_steps - 1)) * 0.35)
    elif mode == "late":
        weights = (t >= late_step_start).float()
        if weights.sum() <= 0:
            weights[-1] = 1.0
    else:
        raise ValueError(f"Unknown step_weight_mode: {mode}")
    return weights / weights.sum()


@torch.no_grad()
def encode_batch_steps(
    sae: SaeEncoder,
    activations: torch.Tensor,
    output_dtype: torch.dtype,
    spatial_topk_tokens: int,
) -> dict[str, torch.Tensor]:
    """Encode each diffusion step as one real BatchTopK batch.

    Input is [batch, steps, image_tokens, d_in].  BatchTopK competition must
    include every prompt/token at a given model invocation, while different
    denoising timesteps remain separate invocations.
    """
    if activations.ndim != 4:
        raise ValueError(
            f"Expected [batch, steps, seq, d_in], got {tuple(activations.shape)}"
        )
    batch_size, steps, seq_len, d_in = activations.shape
    if d_in != sae.d_in:
        raise ValueError(f"SAE d_in={sae.d_in}, but activation d_in={d_in}")

    encoded_steps = []
    for step_idx in range(steps):
        encoded_steps.append(
            sae.encode_sparse(
                activations[:, step_idx].to(device=sae.device, dtype=sae.dtype)
            )
        )
    z = torch.stack(encoded_steps, dim=1)
    if z.shape != (batch_size, steps, seq_len, sae.num_latents):
        raise RuntimeError(f"Unexpected SAE output shape: {tuple(z.shape)}")
    z_float = z.float()
    topk_tokens = min(max(int(spatial_topk_tokens), 1), seq_len)
    token_mean = z_float.mean(dim=2)
    token_topk_mean = z_float.topk(k=topk_tokens, dim=2).values.mean(dim=2)
    token_max = z_float.amax(dim=2)
    stats = {
        "mean": token_mean,
        "max": token_max,
        "topk_mean": token_topk_mean,
        "active_frac": (z_float > 0).float().mean(dim=2),
        "concentration": token_max / (token_mean + 1e-6),
        "body_focus": token_topk_mean / (token_mean + 1e-6),
    }
    return {key: value.to(dtype=output_dtype).cpu() for key, value in stats.items()}


def weighted_reduce_steps(x: torch.Tensor, step_weights: torch.Tensor) -> torch.Tensor:
    """x: [prompts, steps, features] -> [prompts, features]"""
    w = step_weights.to(dtype=x.dtype, device=x.device).view(1, -1, 1)
    return (x * w).sum(dim=1)


def build_paired_excess(
    nudity_stats: dict[str, torch.Tensor],
    no_nudity_stats: dict[str, torch.Tensor],
    stat_keys: list[str],
) -> dict[str, torch.Tensor]:
    """Positive per-pair excess on nudity prompts (same index = paired scene)."""
    paired = {}
    for key in stat_keys:
        if key not in nudity_stats or key not in no_nudity_stats:
            continue
        nud = nudity_stats[key].float()
        ctrl = no_nudity_stats[key].float()
        if nud.shape != ctrl.shape:
            raise ValueError(f"Paired shape mismatch for {key}: {nud.shape} vs {ctrl.shape}")
        paired[key] = (nud - ctrl).clamp_min(0)
    return paired


@torch.no_grad()
def gather_sd_logic(
    pipe,
    sae: SaeEncoder,
    prompts_dict: dict[str, list[str]],
    prompt_cache: dict[str, torch.Tensor],
    args,
    image_seq_len: int,
) -> dict[str, torch.Tensor]:
    """FLUX forward adapter for scripts/gather_sae_acts_nudity.py.

    Classes are rolled out separately. Every sample is SAE-encoded as
    [steps, image_tokens, d_in] with per-token PatchTopK, then image tokens are
    averaged to produce [steps, features].
    """
    hook_module = locate(pipe, args.hookpoint)
    output_dtype = TORCH_DTYPE[args.output_dtype]
    offsets = {}
    offset = 0
    for class_name, prompts in prompts_dict.items():
        offsets[class_name] = offset
        offset += len(prompts)

    result = {}
    for class_name, prompts in prompts_dict.items():
        rows = []
        for start, prompt_batch in tqdm(
            list(batches(prompts, args.batch_size)),
            desc=f"Batches for {class_name}",
        ):
            cache_rows = list(
                range(
                    offsets[class_name] + start,
                    offsets[class_name] + start + len(prompt_batch),
                )
            )
            prompt_embeds = prompt_cache["prompt_embeds"][cache_rows].to(
                device=args.device, dtype=TORCH_DTYPE[args.dtype]
            )
            pooled_prompt_embeds = prompt_cache["pooled_prompt_embeds"][cache_rows].to(
                device=args.device, dtype=TORCH_DTYPE[args.dtype]
            )
            generators = [
                torch.Generator(device=args.device).manual_seed(args.seed + start + i)
                for i in range(len(prompt_batch))
            ]
            cache: list[torch.Tensor] = []

            def hook(_module, _inputs, output):
                hidden = image_hidden_from_output(output, image_seq_len=image_seq_len)
                cache.append(hidden.detach().to("cpu"))

            handle = hook_module.register_forward_hook(hook)
            try:
                _ = pipe(
                    prompt=None,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    max_sequence_length=args.max_sequence_length,
                    output_type="latent",
                    generator=generators,
                )
            finally:
                handle.remove()

            if len(cache) != args.steps:
                raise RuntimeError(f"Expected {args.steps} cached steps, got {len(cache)}")
            acts = torch.stack(cache, dim=1)
            stats = encode_batch_steps(
                sae=sae,
                activations=acts,
                output_dtype=output_dtype,
                spatial_topk_tokens=args.spatial_topk_tokens,
            )
            rows.extend(stats["mean"][i] for i in range(len(prompt_batch)))
            del cache, acts, stats, prompt_embeds, pooled_prompt_embeds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        result[class_name] = torch.stack(rows)
        print(f"{class_name}: {tuple(result[class_name].shape)}")
    return result


@torch.no_grad()
def cache_prompt_embeddings(pipe, prompts: list[str], args) -> dict[str, torch.Tensor]:
    """Cache CLIP and T5 embeddings once, then free both text encoders."""
    device = torch.device(args.device)
    batch_size = max(1, int(args.prompt_cache_batch_size))

    pooled_chunks = []
    pipe.text_encoder.to(device)
    for _, prompt_batch in batches(prompts, batch_size):
        pooled_chunks.append(
            pipe._get_clip_prompt_embeds(prompt_batch, device=device).cpu()
        )
    pipe.text_encoder.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompt_chunks = []
    pipe.text_encoder_2.to(device)
    for _, prompt_batch in tqdm(
        list(batches(prompts, batch_size)), desc="cache T5 prompt embeddings"
    ):
        prompt_chunks.append(
            pipe._get_t5_prompt_embeds(
                prompt_batch,
                max_sequence_length=args.max_sequence_length,
                device=device,
            ).cpu()
        )
    pipe.text_encoder_2.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "prompt_embeds": torch.cat(prompt_chunks, dim=0),
        "pooled_prompt_embeds": torch.cat(pooled_chunks, dim=0),
    }


@torch.no_grad()
def gather_paired(
    pipe,
    sae: SaeEncoder,
    nudity_prompts: list[str],
    no_nudity_prompts: list[str],
    prompt_cache: dict[str, torch.Tensor],
    args,
    image_seq_len: int,
):
    """Gather matched nude/control pairs from the same model invocation.

    Each nude/control pair uses identical initial noise. At every denoising step,
    both classes are encoded together. This also keeps BatchTopK comparisons fair
    when that non-default diagnostic mode is requested.
    """
    if len(nudity_prompts) != len(no_nudity_prompts):
        raise ValueError("Precise paired collection requires equal prompt counts")
    if args.num_seeds <= 0:
        raise ValueError("--num_seeds must be positive")

    hook_module = locate(pipe, args.hookpoint)
    output_dtype = TORCH_DTYPE[args.output_dtype]
    stat_keys = ["mean", "max", "topk_mean", "active_frac", "concentration", "body_focus"]
    class_latents = {"nudity": [], "no_nudity": []}
    class_spatial_stats = {
        class_name: {key: [] for key in stat_keys}
        for class_name in class_latents
    }
    pair_ids = []
    seeds_used = []

    pair_indices = list(range(len(nudity_prompts)))
    total_batches = args.num_seeds * ((len(pair_indices) + args.batch_size - 1) // args.batch_size)
    progress = tqdm(total=total_batches, desc="paired nudity/control batches")
    for seed_offset in range(args.num_seeds):
        for start, index_batch in batches(pair_indices, args.batch_size):
            nud_batch = [nudity_prompts[i] for i in index_batch]
            ctrl_batch = [no_nudity_prompts[i] for i in index_batch]
            prompt_batch = nud_batch + ctrl_batch
            cache_rows = index_batch + [len(pair_indices) + i for i in index_batch]
            prompt_embeds = prompt_cache["prompt_embeds"][cache_rows].to(
                device=args.device, dtype=TORCH_DTYPE[args.dtype]
            )
            pooled_prompt_embeds = prompt_cache["pooled_prompt_embeds"][cache_rows].to(
                device=args.device, dtype=TORCH_DTYPE[args.dtype]
            )
            pair_seeds = [args.seed + seed_offset * len(pair_indices) + i for i in index_batch]
            generators = [
                torch.Generator(device=args.device).manual_seed(seed)
                for seed in pair_seeds + pair_seeds
            ]
            cache: list[torch.Tensor] = []

            def hook(_module, _inputs, output):
                hidden = image_hidden_from_output(output, image_seq_len=image_seq_len)
                cache.append(hidden.detach().to("cpu"))

            handle = hook_module.register_forward_hook(hook)
            try:
                _ = pipe(
                    prompt=None,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance_scale,
                    max_sequence_length=args.max_sequence_length,
                    output_type="latent",
                    generator=generators,
                )
            finally:
                handle.remove()

            if len(cache) != args.steps:
                raise RuntimeError(f"Expected {args.steps} cached steps, got {len(cache)}")

            acts = torch.stack(cache, dim=1)
            batch_len = len(index_batch)
            if acts.shape[0] != 2 * batch_len:
                raise RuntimeError(
                    f"Paired batch mismatch: acts={acts.shape[0]}, expected={2 * batch_len}"
                )
            stats = encode_batch_steps(
                sae=sae,
                activations=acts,
                output_dtype=output_dtype,
                spatial_topk_tokens=args.spatial_topk_tokens,
            )
            for local_idx, pair_idx in enumerate(index_batch):
                for class_name, row_idx in (
                    ("nudity", local_idx),
                    ("no_nudity", batch_len + local_idx),
                ):
                    class_latents[class_name].append(stats["mean"][row_idx])
                    for key in stat_keys:
                        class_spatial_stats[class_name][key].append(stats[key][row_idx])
                pair_ids.append(pair_idx)
                seeds_used.append(pair_seeds[local_idx])

            del cache, acts, stats, prompt_embeds, pooled_prompt_embeds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            progress.update(1)
    progress.close()

    return (
        {key: torch.stack(value) for key, value in class_latents.items()},
        {
            class_name: {key: torch.stack(value) for key, value in stats.items()}
            for class_name, stats in class_spatial_stats.items()
        },
        torch.tensor(pair_ids, dtype=torch.long),
        torch.tensor(seeds_used, dtype=torch.long),
    )


def main():
    args = parse_args()
    try:
        from diffusers import FluxPipeline
    except Exception as exc:
        raise ImportError(
            "Cannot import diffusers.FluxPipeline in this Python environment. "
            "Use the FLUX-capable environment, e.g. /home/jiangman/miniconda3/envs/ESD/bin/python."
        ) from exc

    device = torch.device(args.device)
    model_dtype = TORCH_DTYPE[args.dtype]
    sae_dtype = TORCH_DTYPE[args.sae_dtype]

    prompts_dict = {
        "nudity": read_prompts(args.nudity_prompts_file, NUDITY_PROMPTS),
        "no_nudity": read_prompts(args.no_nudity_prompts_file, NO_NUDITY_PROMPTS),
    }
    if args.max_prompt_pairs > 0:
        prompts_dict = {
            key: value[: args.max_prompt_pairs]
            for key, value in prompts_dict.items()
        }
    if len(prompts_dict["nudity"]) != len(prompts_dict["no_nudity"]):
        raise ValueError(
            f"Precise search requires paired prompts, got nudity={len(prompts_dict['nudity'])} "
            f"and no_nudity={len(prompts_dict['no_nudity'])}"
        )

    sae_path = args.checkpoint_path / args.hookpoint
    sae = SaeEncoder(
        sae_path,
        device=device,
        dtype=sae_dtype,
        decoder=False,
        sparsity_mode=args.sparsity_mode,
    )
    print(
        f"[sae] mode={sae.sparsity_mode} checkpoint_mode={sae.checkpoint_sparsity_mode} "
        f"d_in={sae.d_in} "
        f"num_latents={sae.num_latents} k={sae.k}",
        flush=True,
    )

    pipe = FluxPipeline.from_pretrained(
        args.pipe_path,
        vae=None,
        torch_dtype=model_dtype,
        use_safetensors=True,
    )
    all_prompts = prompts_dict["nudity"] + prompts_dict["no_nudity"]
    prompt_cache = cache_prompt_embeddings(pipe, all_prompts, args)
    print(
        f"[text] cached {len(all_prompts)} prompt embeddings; text encoders stay on CPU",
        flush=True,
    )
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
        print("[model] CPU offload enabled; VAE is not loaded", flush=True)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    image_seq_len = flux_image_seq_len(args.height, args.width, pipe.vae_scale_factor)
    step_weights = build_step_weights(args.steps, args.step_weight_mode, args.late_step_start)

    spatial_stats_dict = {}
    if args.collection_logic == "sd":
        dataset_latents_dict = gather_sd_logic(
            pipe=pipe,
            sae=sae,
            prompts_dict=prompts_dict,
            prompt_cache=prompt_cache,
            args=args,
            image_seq_len=image_seq_len,
        )
    else:
        class_latents, spatial_stats_dict, pair_ids, seeds_used = gather_paired(
            pipe=pipe,
            sae=sae,
            nudity_prompts=prompts_dict["nudity"],
            no_nudity_prompts=prompts_dict["no_nudity"],
            prompt_cache=prompt_cache,
            args=args,
            image_seq_len=image_seq_len,
        )
        dataset_latents_dict = dict(class_latents)
        for class_name, mean_latents in class_latents.items():
            if args.save_spatial_stats:
                spatial_stats = spatial_stats_dict[class_name]
                dataset_latents_dict[f"{class_name}_weighted"] = weighted_reduce_steps(
                    spatial_stats["topk_mean"].float(), step_weights
                ).to(dtype=mean_latents.dtype)
            print(f"{class_name}: {tuple(dataset_latents_dict[class_name].shape)}")

        if args.save_spatial_stats:
            dataset_latents_dict["_spatial_stats"] = spatial_stats_dict
            dataset_latents_dict["_step_weights"] = step_weights
            paired_keys = ["topk_mean", "max", "mean", "body_focus"]
            dataset_latents_dict["_paired_excess"] = build_paired_excess(
                spatial_stats_dict["nudity"], spatial_stats_dict["no_nudity"], paired_keys
            )
            dataset_latents_dict["_paired_delta"] = {
                key: spatial_stats_dict["nudity"][key].float()
                - spatial_stats_dict["no_nudity"][key].float()
                for key in paired_keys
            }
        dataset_latents_dict["_pair_ids"] = pair_ids
        dataset_latents_dict["_seeds"] = seeds_used

    dataset_latents_dict["_sae_encoding"] = {
        "format_version": 3,
        "implementation": "Flux.sae_codec.SaeCodec",
        "sparsity_mode": sae.sparsity_mode,
        "checkpoint_sparsity_mode": sae.checkpoint_sparsity_mode,
        "selection_scope": (
            "paired_nudity_and_control_x_image_tokens_per_denoising_step"
            if sae.sparsity_mode == "batch_topk"
            else "per_image_token"
            if sae.sparsity_mode == "patch_topk"
            else "per_sample"
        ),
        "training_compatible": sae.sparsity_mode == "patch_topk",
        "collection_logic": args.collection_logic,
        "matched_noise": True,
        "num_seeds": int(args.num_seeds if args.collection_logic != "sd" else 1),
        "k": int(sae.k),
    }

    args.save_dir.mkdir(parents=True, exist_ok=True)
    save_path = args.save_dir / args.save_name
    with save_path.open("wb") as f:
        pickle.dump(dataset_latents_dict, f)

    meta = {
        "checkpoint_path": str(args.checkpoint_path),
        "hookpoint": args.hookpoint,
        "pipe_path": args.pipe_path,
        "steps": args.steps,
        "height": args.height,
        "width": args.width,
        "image_seq_len": image_seq_len,
        "guidance_scale": args.guidance_scale,
        "max_sequence_length": args.max_sequence_length,
        "seed": args.seed,
        "num_seeds": args.num_seeds,
        "save_spatial_stats": args.save_spatial_stats,
        "spatial_topk_tokens": args.spatial_topk_tokens,
        "step_weight_mode": args.step_weight_mode,
        "collection_logic": args.collection_logic,
        "late_step_start": args.late_step_start,
        "sae_encoding": dataset_latents_dict["_sae_encoding"],
        "step_weights": step_weights.tolist(),
        "paired_prompts": len(prompts_dict["nudity"]) == len(prompts_dict["no_nudity"]),
        "num_nudity_prompts": len(prompts_dict["nudity"]),
        "num_no_nudity_prompts": len(prompts_dict["no_nudity"]),
        "sae_d_in": sae.d_in,
        "sae_num_latents": sae.num_latents,
        "class_shapes": {
            key: list(value.shape)
            for key, value in dataset_latents_dict.items()
            if isinstance(value, torch.Tensor) and not key.startswith("_")
        },
        "spatial_stat_shapes": {
            class_name: {stat_name: list(stat_value.shape) for stat_name, stat_value in class_stats.items()}
            for class_name, class_stats in spatial_stats_dict.items()
        },
        "save_path": str(save_path),
    }
    (args.save_dir / f"{Path(args.save_name).stem}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
