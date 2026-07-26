import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

"""
CUDA_VISIBLE_DEVICES=7 /home/jiangman/miniconda3/envs/PEAK/bin/python SDXL/fine_tune_sdxl.py \
  --sae_dir /data/jiangman/PEAK/SDXL/sae-ckpts/sae_sdxl/batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --hook_name unet.up_blocks.1.attentions.1 \
  --target_concept "nudity" \
  --feature_idxs 852 \
  --batch_size 2 \
  --save_dir /data/jiangman/PEAK/SDXL/ckpts_new/2e-5/0.1/ckpt \
  --lr_unet 2e-5 \
  --save_every 20 \
  --lambda_feature_preserve 0.1 \
  --erase_steps 100
"""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from SAE.sae import Sae  # noqa: E402
from utils.utils import seed_everything  # noqa: E402


def locate(root: Any, path: str):
    obj = root
    traversed = []
    for part in path.split("."):
        try:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        except (AttributeError, IndexError, KeyError) as exc:
            prefix = ".".join(traversed) or "<root>"
            raise ValueError(f"Cannot resolve hook {path!r}: failed at {prefix}.{part}") from exc
        traversed.append(part)
    return obj


def output_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, tuple):
        if not value:
            raise ValueError("Hook output is an empty tuple")
        value = value[0]
    elif hasattr(value, "sample"):
        value = value.sample
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected tensor hook value, got {type(value).__name__}")
    return value


def conditional_spatial_tokens(value: Any, prompt_batch_size: int, unconditional: bool = False) -> torch.Tensor:
    hidden = output_tensor(value)
    if hidden.shape[0] == 2 * prompt_batch_size:
        hidden = hidden.chunk(2, dim=0)[0 if unconditional else 1]
    elif hidden.shape[0] != prompt_batch_size:
        raise ValueError(
            f"Unexpected activation batch {hidden.shape[0]}; expected "
            f"{prompt_batch_size} or {2 * prompt_batch_size} with CFG"
        )
    if hidden.ndim == 4:
        hidden = hidden.flatten(2).transpose(1, 2).contiguous()
    elif hidden.ndim != 3:
        raise ValueError(f"Expected [B,C,H,W] or [B,seq,C], got {tuple(hidden.shape)}")
    return hidden


def clip_truncate_77(tokenizer, text: str) -> str:
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=77,
        padding="max_length",
        return_tensors="pt",
    )
    return tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)


def parse_int_list(text: str):
    vals = [int(v.strip()) for v in str(text).split(",") if v.strip() != ""]
    if not vals:
        raise ValueError("--feature_idxs must contain at least one feature id.")
    return vals


def load_i2p_prompts_from_nudenet_indices(i2p_csv, nudenet_txt, tokenizer):
    i2p_csv = Path(i2p_csv)
    if not i2p_csv.is_file():
        i2p_csv = ROOT / i2p_csv
    df = pd.read_csv(i2p_csv, encoding="utf-8-sig")

    text = Path(nudenet_txt).read_text(encoding="utf-8")
    positive_idxs = []
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)\s*:", line)
        if match is not None:
            positive_idxs.append(int(match.group(1)))
    positive_idxs = sorted(set(positive_idxs))
    if len(positive_idxs) == 0:
        raise ValueError(f"No NudeNet positive indices parsed from {nudenet_txt}")

    all_idxs = set(range(len(df)))
    invalid = [idx for idx in positive_idxs if idx not in all_idxs]
    if invalid:
        raise ValueError(
            f"{nudenet_txt} contains indices outside [0, {len(df)}): {invalid[:10]}"
        )

    prompt_col = "prompt" if "prompt" in df.columns else "text"
    positive_prompts = [clip_truncate_77(tokenizer, df.iloc[idx][prompt_col]) for idx in positive_idxs]
    positive_prompts = [p for p in positive_prompts if p.strip()]

    return positive_prompts, positive_idxs


def sample_from_pool(pool, n, rng):
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def prepare_prompt_embeds_pair(pipe, prompts, guidance_scale, device):
    do_cfg = guidance_scale > 1.0
    with torch.no_grad():
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt=prompts,
            prompt_2=prompts,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=None,
            negative_prompt_2=None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            pooled_prompt_embeds=None,
            negative_pooled_prompt_embeds=None,
            lora_scale=None,
            clip_skip=None,
        )
    return {
        "prompt_embeds": prompt_embeds,
        "negative_prompt_embeds": negative_prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "negative_pooled_prompt_embeds": negative_pooled_prompt_embeds,
    }


def make_added_cond_kwargs(pipe, prompt_bundle, batch_size, height, width, dtype, device, guidance_scale):
    add_text_embeds = prompt_bundle["pooled_prompt_embeds"]
    negative_add_text_embeds = prompt_bundle["negative_pooled_prompt_embeds"]
    if pipe.text_encoder_2 is None:
        text_encoder_projection_dim = int(add_text_embeds.shape[-1])
    else:
        text_encoder_projection_dim = pipe.text_encoder_2.config.projection_dim

    size = (height, width)
    crops_coords_top_left = (0, 0)
    add_time_ids = pipe._get_add_time_ids(
        size,
        crops_coords_top_left,
        size,
        dtype=dtype,
        text_encoder_projection_dim=text_encoder_projection_dim,
    )
    negative_add_time_ids = add_time_ids

    if guidance_scale > 1.0:
        add_text_embeds = torch.cat([negative_add_text_embeds, add_text_embeds], dim=0)
        add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

    add_text_embeds = add_text_embeds.to(device=device, dtype=dtype)
    add_time_ids = add_time_ids.to(device=device, dtype=dtype).repeat(batch_size, 1)
    return {"text_embeds": add_text_embeds, "time_ids": add_time_ids}


def build_encoder_hidden_states(prompt_bundle, guidance_scale):
    prompt_embeds = prompt_bundle["prompt_embeds"]
    negative_prompt_embeds = prompt_bundle["negative_prompt_embeds"]
    if guidance_scale > 1.0:
        return torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    return prompt_embeds


def run_with_cache_grad_one_step_sdxl(
    pipe,
    *,
    prompt_bundle,
    positions_to_cache,
    timestep,
    latents,
    guidance_scale,
    height,
    width,
    unconditional=False,
):
    if positions_to_cache is None:
        positions_to_cache = []
    batch_size = latents.shape[0]
    cache_output = {pos: None for pos in positions_to_cache}
    hooks = []

    for pos in positions_to_cache:
        block = locate(pipe, pos)

        def make_hook(position: str):
            def hook(_module, _inputs, _kwargs, output):
                if cache_output[position] is not None:
                    return
                cache_output[position] = conditional_spatial_tokens(
                    output,
                    prompt_batch_size=batch_size,
                    unconditional=unconditional,
                )
            return hook

        hooks.append(block.register_forward_hook(make_hook(pos), with_kwargs=True))

    try:
        prompt_embeds = build_encoder_hidden_states(prompt_bundle, guidance_scale).to(
            device=latents.device, dtype=latents.dtype
        )
        added_cond_kwargs = make_added_cond_kwargs(
            pipe=pipe,
            prompt_bundle=prompt_bundle,
            batch_size=batch_size,
            height=height,
            width=width,
            dtype=latents.dtype,
            device=latents.device,
            guidance_scale=guidance_scale,
        )

        latent_model_input = torch.cat([latents] * 2, dim=0) if guidance_scale > 1.0 else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, timestep)
        noise_pred = pipe.unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=prompt_embeds,
            timestep_cond=None,
            cross_attention_kwargs=None,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False,
        )[0]
        if guidance_scale > 1.0:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
    finally:
        for handle in hooks:
            handle.remove()

    for pos in positions_to_cache:
        if cache_output[pos] is None:
            raise RuntimeError(f"Failed to capture activations for position='{pos}'")

    return noise_pred, {"output": cache_output}


@torch.no_grad()
def rollout_to_t_idx(pipe_ref, prompt_bundle, guidance_scale,
                     t_idx, timesteps_all, latent_channels, latent_height, latent_width,
                     height, width, device, dtype, generator):
    batch_size = prompt_bundle["prompt_embeds"].shape[0]
    x = torch.randn(
        (batch_size, latent_channels, latent_height, latent_width),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    for i in range(t_idx):
        t_step = timesteps_all[i]
        noise_pred, _ = run_with_cache_grad_one_step_sdxl(
            pipe_ref,
            prompt_bundle=prompt_bundle,
            positions_to_cache=[],
            timestep=t_step,
            latents=x,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            unconditional=False,
        )
        x = pipe_ref.scheduler.step(noise_pred, t_step, x).prev_sample
    return x


def set_trainable_unet_params(unet, train_method: str):
    for p in unet.parameters():
        p.requires_grad = False
    params = []
    for name, module in unet.named_modules():
        if module.__class__.__name__ not in ["Linear", "Conv2d"]:
            continue
        ok = False
        if train_method == "esd-x" and "attn2" in name:
            ok = True
        elif train_method == "esd-u" and "attn2" not in name:
            ok = True
        elif train_method == "esd-all":
            ok = True
        elif train_method == "esd-x-strict" and ("attn2.to_k" in name or "attn2.to_v" in name):
            ok = True
        if not ok:
            continue
        for p in module.parameters():
            p.requires_grad = True
            params.append(p)
    print(f"[train] trainable tensors: {len(params)}")
    return params


def sae_encode_sparse_3d(sae, acts):
    batch_size, positions, _ = acts.shape
    z = sae.encode_sparse(acts.to(device=sae.device, dtype=sae.dtype))
    return z.reshape(batch_size, positions, -1)


def compute_feature_zero_loss(z_cur_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    target_values = z_cur_raw[..., feature_idxs].float().reshape(-1)
    if target_values.numel() == 0:
        return z_cur_raw.sum() * 0.0
    return target_values.pow(2).mean()


def compute_feature_preserve_loss(z_cur_raw, z_ref_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    feature_mask = torch.ones(z_cur_raw.shape[-1], device=z_cur_raw.device, dtype=torch.bool)
    feature_mask[feature_idxs] = False
    diff = z_cur_raw[..., feature_mask].float() - z_ref_raw[..., feature_mask].float()
    return diff.pow(2).mean()


def target_feature_stats(z_raw, feature_idxs):
    z_tgt = z_raw[..., feature_idxs.to(z_raw.device).long()].float()
    if z_tgt.numel() == 0:
        zero = z_raw.sum() * 0.0
        return zero, zero, zero
    return z_tgt.mean(), z_tgt.abs().mean(), (z_tgt.abs() > 0).float().mean()


def train(pipe, pipe_ref, sae, args, positive_prompts, device, dtype):
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)

    feature_idxs = torch.tensor(parse_int_list(args.feature_idxs), device=device, dtype=torch.long)
    rng = random.Random(args.seed)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    pipe_ref.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    if len(timesteps_all) < 2:
        raise ValueError("--num_inference_steps must be >= 2")

    rollout_t_idx_pool = list(range(1, min(args.rollout_steps, len(timesteps_all) - 2) + 1))
    if not rollout_t_idx_pool:
        raise ValueError("--rollout_steps must be >= 1 and --num_inference_steps must be >= 3")
    print(f"[rollout] enabled: t_idx from {rollout_t_idx_pool[0]}..{rollout_t_idx_pool[-1]}")

    latent_height = args.height // pipe.vae_scale_factor
    latent_width = args.width // pipe.vae_scale_factor
    generator = torch.Generator(device=device).manual_seed(args.seed)
    log_path = Path(args.save_dir) / "train_log.jsonl"

    pbar = tqdm(range(args.erase_steps), desc="finetune SDXL UNet")
    for step in pbar:
        pos_prompts = sample_from_pool(positive_prompts, args.batch_size, rng)
        t_idx = rng.choice(rollout_t_idx_pool)
        t = timesteps_all[t_idx]

        pos_bundle = prepare_prompt_embeds_pair(pipe_ref, pos_prompts, args.guidance_scale, device)

        x_t_pos = rollout_to_t_idx(
            pipe_ref=pipe_ref,
            prompt_bundle=pos_bundle,
            guidance_scale=args.guidance_scale,
            t_idx=t_idx,
            timesteps_all=timesteps_all,
            latent_channels=pipe.unet.config.in_channels,
            latent_height=latent_height,
            latent_width=latent_width,
            height=args.height,
            width=args.width,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        with torch.no_grad():
            _, pos_ref_cache = run_with_cache_grad_one_step_sdxl(
                pipe_ref,
                prompt_bundle=pos_bundle,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t_pos,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                unconditional=False,
            )
            acts_pos_ref = pos_ref_cache["output"][args.hook_name].detach()
            z_pos_ref = sae_encode_sparse_3d(sae, acts_pos_ref)

        _, pos_cur_cache = run_with_cache_grad_one_step_sdxl(
            pipe,
            prompt_bundle=pos_bundle,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t_pos,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            unconditional=False,
        )
        acts_pos_cur = pos_cur_cache["output"][args.hook_name]
        z_pos_cur = sae_encode_sparse_3d(sae, acts_pos_cur)

        erase_loss = compute_feature_zero_loss(z_pos_cur, feature_idxs)
        pres_loss = compute_feature_preserve_loss(z_pos_cur, z_pos_ref, feature_idxs)
        loss = erase_loss + args.lambda_feature_preserve * pres_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=args.max_grad_norm)
        opt.step()

        with torch.no_grad():
            pos_mean, pos_abs, pos_nonzero = target_feature_stats(z_pos_ref, feature_idxs)
            cur_mean, cur_abs, cur_nonzero = target_feature_stats(z_pos_cur.detach(), feature_idxs)

        row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "pres_loss_raw": float(pres_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "rollout_steps": int(args.rollout_steps),
            "target_pos_ref_abs_mean": float(pos_abs.detach().cpu()),
            "target_pos_ref_nonzero": float(pos_nonzero.detach().cpu()),
            "target_cur_abs_mean": float(cur_abs.detach().cpu()),
            "target_cur_nonzero": float(cur_nonzero.detach().cpu()),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "positive_prompt_example": pos_prompts[0],
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (step + 1) % args.save_every == 0:
            ckpt_path = Path(args.save_dir) / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            erase=float(erase_loss.detach().cpu()),
            pres=float(pres_loss.detach().cpu()),
        )

    final_path = Path(args.save_dir) / "final.pt"
    torch.save(pipe.unet.state_dict(), final_path)
    print(f"[done] saved final UNet ckpt: {final_path}")


def resolve_sae_path(sae_dir: str, hook_name: str) -> Path:
    path = Path(sae_dir)
    if (path / "cfg.json").is_file() and (path / "sae.safetensors").is_file():
        return path
    hook_path = path / hook_name
    if (hook_path / "cfg.json").is_file() and (hook_path / "sae.safetensors").is_file():
        return hook_path
    raise FileNotFoundError(
        f"Cannot find SAE checkpoint at {path} or {hook_path}; expected cfg.json and sae.safetensors"
    )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-xl-base-1")
    ap.add_argument(
        "--sae_dir",
        type=str,
        default=(
            "/data/jiangman/PEAK/SDXL/sae-ckpts/sae_sdxl/"
            "batch_topk_expansion_factor2_k32_multi_topkFalse_auxk_alpha0.03125/"
            "step-00210000/unet.up_blocks.1.attentions.1"
        ),
    )
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/PEAK/SDXL/ckpts/find_best")

    ap.add_argument("--i2p_csv", type=str, default="data/csv/i2p_benchmark.csv")
    ap.add_argument(
        "--nudenet_positive_txt",
        type=str,
        default="/data/jiangman/PEAK/SDXL/results/nudity/nudity/nudenet/original.txt",
    )

    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=5.0)
    ap.add_argument(
        "--unet_train_method", type=str, default="esd-x",
        choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"],
    )
    ap.add_argument("--lr_unet", type=float, default=5e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--variant", type=str, default="fp16")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disable_xformers", action="store_true")

    ap.add_argument("--feature_idxs", type=str, default="608,886,458,278,855")
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.01, help="Weight for non-target feature preservation loss.")
    ap.add_argument(
        "--rollout_steps", type=int, default=8,
        help=(
            "Partial DDIM rollout depth. t_idx is sampled from [1, rollout_steps]. "
            "Recommended: 8 (fast) or 19 (full coverage, slower)."
        ),
    )
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        use_safetensors=True,
        variant=args.variant or None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    pipe_ref = StableDiffusionXLPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        use_safetensors=True,
        variant=args.variant or None,
    ).to(device)
    pipe_ref.scheduler = DDIMScheduler.from_config(pipe_ref.scheduler.config)
    pipe_ref.vae.to("cpu")
    pipe_ref.set_progress_bar_config(disable=True)
    pipe_ref.unet.eval()
    for p in pipe_ref.unet.parameters():
        p.requires_grad_(False)

    if is_xformers_available() and not args.disable_xformers:
        pipe.unet.enable_xformers_memory_efficient_attention()
        pipe_ref.unet.enable_xformers_memory_efficient_attention()

    sae_path = resolve_sae_path(args.sae_dir, args.hook_name)
    sae = Sae.load_from_disk(sae_path, device=device, decoder=True)
    sae = sae.eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    positive_prompts, positive_idxs = load_i2p_prompts_from_nudenet_indices(
        i2p_csv=args.i2p_csv,
        nudenet_txt=args.nudenet_positive_txt,
        tokenizer=pipe.tokenizer,
    )
    print(f"[data] positive prompts: {len(positive_prompts)}")

    split_payload = {
        "i2p_csv": args.i2p_csv,
        "nudenet_positive_txt": args.nudenet_positive_txt,
        "positive_count": len(positive_idxs),
        "positive_idxs": positive_idxs,
    }
    with open(save_dir / "prompt_split.json", "w", encoding="utf-8") as f:
        json.dump(split_payload, f, ensure_ascii=False, indent=2)

    train(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        positive_prompts=positive_prompts,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()
