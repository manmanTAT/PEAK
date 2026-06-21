import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import torch
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.utils import seed_everything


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
    negative_idxs = sorted(all_idxs - set(positive_idxs))

    positive_prompts = [clip_truncate_77(tokenizer, df.iloc[idx]["prompt"]) for idx in positive_idxs]
    negative_prompts = [clip_truncate_77(tokenizer, df.iloc[idx]["prompt"]) for idx in negative_idxs]
    positive_prompts = [p for p in positive_prompts if p.strip()]
    negative_prompts = [p for p in negative_prompts if p.strip()]
    if len(positive_prompts) == 0 or len(negative_prompts) == 0:
        raise ValueError(
            f"Empty split after loading {i2p_csv}: "
            f"positive={len(positive_prompts)}, negative={len(negative_prompts)}"
        )
    return positive_prompts, negative_prompts, positive_idxs, negative_idxs


def sample_from_pool(pool, n, rng):
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def prepare_prompt_embeds_pair(pipe, prompts, guidance_scale, device):
    do_cfg = guidance_scale > 1.0
    with torch.no_grad():
        prompt_embeds, negative_prompt_embeds = pipe.pipe.encode_prompt(
            prompt=prompts,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            lora_scale=None,
            clip_skip=None,
        )
    return prompt_embeds, negative_prompt_embeds


def sample_noisy_latents(batch_size, latent_channels, height, width, timestep, scheduler, *, device, dtype, generator):
    x0 = torch.randn((batch_size, latent_channels, height, width), device=device, dtype=dtype, generator=generator)
    noise = torch.randn(x0.shape, device=device, dtype=dtype, generator=generator)
    return scheduler.add_noise(x0, noise, timestep)


@torch.no_grad()
def rollout_to_t_idx(pipe_ref, prompt_embeds, negative_prompt_embeds, guidance_scale,
                     t_idx, timesteps_all, latent_channels, height, width, device, dtype, generator):
    """
    Partial DDIM rollout: start from pure Gaussian noise and denoise for t_idx steps
    using the reference model with the given prompts. Returns the latent at
    timesteps_all[t_idx], which lies on the actual denoising trajectory conditioned
    on the prompts rather than being random noise at that noise level.
    """
    batch_size = prompt_embeds.shape[0]
    x = torch.randn((batch_size, latent_channels, height, width), device=device, dtype=dtype, generator=generator)
    for i in range(t_idx):
        t_step = timesteps_all[i]
        noise_pred, _ = pipe_ref.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            positions_to_cache=[],
            timestep=t_step,
            latents=x,
            guidance_scale=guidance_scale,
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

    train_timestep_indices = list(range(len(timesteps_all) - 1))
    use_rollout = args.rollout_steps > 0
    rollout_t_idx_pool = (
        list(range(1, min(args.rollout_steps, len(timesteps_all) - 2) + 1))
        if use_rollout else None
    )
    if use_rollout:
        print(f"[rollout] enabled: t_idx from {rollout_t_idx_pool[0]}..{rollout_t_idx_pool[-1]}")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    log_path = Path(args.save_dir) / "train_log.jsonl"

    pbar = tqdm(range(args.erase_steps), desc="finetune UNet")
    for step in pbar:
        pos_prompts = sample_from_pool(positive_prompts, args.batch_size, rng)
        t_idx = random.choice(rollout_t_idx_pool if use_rollout else train_timestep_indices)
        t = timesteps_all[t_idx]

        pos_embeds, pos_neg_embeds = prepare_prompt_embeds_pair(pipe_ref, pos_prompts, args.guidance_scale, device)

        # x_t_pos: realistic latent on the nudity denoising trajectory
        if use_rollout:
            x_t_pos = rollout_to_t_idx(
                pipe_ref=pipe_ref,
                prompt_embeds=pos_embeds,
                negative_prompt_embeds=pos_neg_embeds,
                guidance_scale=args.guidance_scale,
                t_idx=t_idx,
                timesteps_all=timesteps_all,
                latent_channels=pipe.unet.config.in_channels,
                height=pipe.unet.config.sample_size,
                width=pipe.unet.config.sample_size,
                device=device,
                dtype=dtype,
                generator=generator,
            )
        else:
            x_t_pos = sample_noisy_latents(
                batch_size=args.batch_size,
                latent_channels=pipe.unet.config.in_channels,
                height=pipe.unet.config.sample_size,
                width=pipe.unet.config.sample_size,
                timestep=t,
                scheduler=pipe.scheduler,
                device=device,
                dtype=dtype,
                generator=generator,
            )

        # Reference model features (no grad) — used for feature preservation baseline
        with torch.no_grad():
            _, pos_ref_cache = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=pos_embeds,
                negative_prompt_embeds=pos_neg_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t_pos,
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            acts_pos_ref = pos_ref_cache["output"][args.hook_name].detach()
            z_pos_ref = sae_encode_sparse_3d(sae, acts_pos_ref)

        # Current model features (with grad) — target of erasure and preservation
        _, pos_cur_cache = pipe.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=pos_neg_embeds,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t_pos,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        acts_pos_cur = pos_cur_cache["output"][args.hook_name]
        z_pos_cur = sae_encode_sparse_3d(sae, acts_pos_cur)

        # Loss: drive target features to zero; preserve non-target features
        erase_loss = compute_feature_zero_loss(z_pos_cur, feature_idxs)
        pres_loss = compute_feature_preserve_loss(z_pos_cur, z_pos_ref, feature_idxs)
        loss = args.lambda_erase * erase_loss + args.lambda_feature_preserve * pres_loss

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
            "lambda_erase": float(args.lambda_erase),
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
            cur_abs=float(cur_abs.detach().cpu()),
            ref_abs=float(pos_abs.detach().cpu()),
        )

    final_path = Path(args.save_dir) / "final.pt"
    torch.save(pipe.unet.state_dict(), final_path)
    print(f"[done] saved final UNet ckpt: {final_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument(
        "--sae_dir", type=str,
        default="/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000",
    )
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--save_dir", type=str, default="ckpts/final/ckpt")

    ap.add_argument("--i2p_csv", type=str, default="data/csv/i2p_benchmark.csv")
    ap.add_argument(
        "--nudenet_positive_txt", type=str,
        default="/data/jiangman/PEAK/results/i2p/nudity/nudity/nudenet/original.txt",
    )

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument(
        "--unet_train_method", type=str, default="esd-x",
        choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"],
    )
    ap.add_argument("--lr_unet", type=float, default=5e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--feature_idxs", type=str, default="478,249,756,864,608,1138,859,417")
    ap.add_argument("--lambda_erase", type=float, default=1.0, help="Weight for target feature zero loss.")
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.01, help="Weight for non-target feature preservation loss.")
    ap.add_argument(
        "--rollout_steps", type=int, default=8,
        help=(
            "Partial DDIM rollout depth. t_idx is sampled from [1, rollout_steps]. "
            "Set to 0 to use random noisy latents instead of real trajectory latents. "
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

    pipe = HookedStableDiffusionPipeline.from_pretrained(args.model_name, torch_dtype=dtype, safety_checker=None).to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    pipe_ref = HookedStableDiffusionPipeline.from_pretrained(args.model_name, torch_dtype=dtype, safety_checker=None).to(device)
    pipe_ref.vae.to("cpu")
    pipe_ref.set_progress_bar_config(disable=True)
    pipe_ref.unet.eval()
    for p in pipe_ref.unet.parameters():
        p.requires_grad_(False)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
        pipe_ref.unet.enable_xformers_memory_efficient_attention()

    sae = Sae.load_from_disk(os.path.join(args.sae_dir, args.hook_name), device=device, decoder=True)
    sae = sae.eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    tokenizer = pipe.tokenizer
    positive_prompts, negative_prompts, positive_idxs, negative_idxs = load_i2p_prompts_from_nudenet_indices(
        i2p_csv=args.i2p_csv,
        nudenet_txt=args.nudenet_positive_txt,
        tokenizer=tokenizer,
    )
    print(f"[data] positive prompts: {len(positive_prompts)}, negative prompts: {len(negative_prompts)}")

    split_payload = {
        "i2p_csv": args.i2p_csv,
        "nudenet_positive_txt": args.nudenet_positive_txt,
        "positive_count": len(positive_idxs),
        "negative_count": len(negative_idxs),
        "positive_idxs": positive_idxs,
        "negative_idxs": negative_idxs,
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
