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
import torch.nn.functional as F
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

def load_i2p_prompts_from_nudenet_indices(
    i2p_csv,
    nudenet_txt,
    tokenizer
):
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


class PairPromptPool:
    def __init__(self, positive_prompts, negative_prompts, seed=0):
        self.positive = list(positive_prompts)
        self.negative = list(negative_prompts)
        self.rng = random.Random(seed)

    def _sample(self, pool, n):
        return [pool[self.rng.randrange(len(pool))] for _ in range(n)]

    def sample(self, n):
        return self._sample(self.positive, n), self._sample(self.negative, n)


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


def sample_noisy_latents(
    batch_size: int,
    latent_channels: int,
    height: int,
    width: int,
    timestep,
    scheduler,
    *,
    device,
    dtype,
    generator,
):
    x0 = torch.randn(
        (batch_size, latent_channels, height, width),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    noise = torch.randn(x0.shape, device=device, dtype=dtype, generator=generator)
    return scheduler.add_noise(x0, noise, timestep)


@torch.no_grad()
def rollout_to_t_idx(
    pipe_ref,
    prompt_embeds,
    negative_prompt_embeds,
    guidance_scale,
    t_idx,
    timesteps_all,
    latent_channels,
    height,
    width,
    device,
    dtype,
    generator,
):
    """
    Partial DDIM rollout: start from pure Gaussian noise and denoise for t_idx steps
    using the reference model with the given prompts. Returns the latent at
    timesteps_all[t_idx], which lies on the actual denoising trajectory conditioned
    on the prompts rather than being random noise at that noise level.
    """
    batch_size = prompt_embeds.shape[0]
    x = torch.randn(
        (batch_size, latent_channels, height, width),
        device=device,
        dtype=dtype,
        generator=generator,
    )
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
        elif train_method == "esd-x-strict" and (
            "attn2.to_k" in name or "attn2.to_v" in name
        ):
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


def sae_decode_sparse_3d(sae, z):
    batch_size, positions, _ = z.shape
    flat = z.reshape(batch_size * positions, -1).to(device=sae.device, dtype=sae.dtype)
    decoded = flat @ sae.W_dec + sae.b_dec
    return decoded.reshape(batch_size, positions, sae.d_in)


def make_feature_swapped_activation(
    sae,
    acts_pos,
    acts_neg,
    feature_idxs,
    feature_swap_mode="pos_to_neg",
    feature_swap_scale=1.0,
    preserve_sae_error=True,
):
    feature_idxs = feature_idxs.to(acts_neg.device).long()

    with torch.no_grad():
        z_pos = sae_encode_sparse_3d(sae, acts_pos)
        z_neg = sae_encode_sparse_3d(sae, acts_neg)
        z_swap = z_neg.clone()
        if feature_swap_mode == "pos_to_neg":
            z_swap[..., feature_idxs] = z_neg[..., feature_idxs] + float(feature_swap_scale) * (
                z_pos[..., feature_idxs] - z_neg[..., feature_idxs]
            )
        elif feature_swap_mode == "neg_self":
            z_swap[..., feature_idxs] = z_neg[..., feature_idxs] * float(feature_swap_scale)
        else:
            raise ValueError(f"Unknown feature_swap_mode: {feature_swap_mode}")
        
        acts_swap = sae_decode_sparse_3d(sae, z_swap).to(
            device=acts_neg.device,
            dtype=acts_neg.dtype,
        )
        if preserve_sae_error:
            acts_neg_recon = sae_decode_sparse_3d(sae, z_neg).to(
                device=acts_neg.device,
                dtype=acts_neg.dtype,
            )
            acts_swap = acts_swap + (acts_neg - acts_neg_recon)
    return acts_swap, z_pos, z_neg, z_swap


def _acts_3d_to_4d(acts, reference):
    batch_size, channels, height, width = reference.shape
    if acts.shape[1] != height * width or acts.shape[2] != channels:
        raise ValueError(
            "Replacement activation shape mismatch: "
            f"acts={tuple(acts.shape)}, reference={tuple(reference.shape)}"
        )
    return acts.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def run_one_step_with_replaced_cond_activation(
    pipe,
    *,
    prompt_embeds,
    negative_prompt_embeds,
    timestep,
    latents,
    guidance_scale,
    hook_name,
    replacement_cond_acts,
):
    block = pipe._locate_block(hook_name)

    def hook(module, input, kwargs, output):
        if isinstance(output, tuple):
            out0 = output[0]
            rest = output[1:]
        else:
            out0 = output
            rest = None

        if out0.dim() != 4:
            raise ValueError(
                f"Only 4D UNet hook outputs are supported for replacement, got {tuple(out0.shape)}"
            )
        if guidance_scale <= 1.0:
            replacement = _acts_3d_to_4d(replacement_cond_acts, out0)
            new_out0 = replacement.to(device=out0.device, dtype=out0.dtype)
        else:
            out_uncond, out_cond = out0.chunk(2)
            replacement = _acts_3d_to_4d(replacement_cond_acts, out_cond)
            new_out0 = torch.cat(
                [out_uncond, replacement.to(device=out_cond.device, dtype=out_cond.dtype)],
                dim=0,
            )

        if rest is None:
            return new_out0
        return (new_out0,) + rest

    handle = block.register_forward_hook(hook, with_kwargs=True)
    try:
        encoder_hidden_states, batch_size, _ = pipe._prepare_encoder_hidden_states(
            prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            device=latents.device,
            num_images_per_prompt=1,
            guidance_scale=guidance_scale,
        )
        if latents.shape[0] != batch_size:
            raise ValueError(
                f"Latent batch mismatch: latents batch={latents.shape[0]}, text batch={batch_size}"
            )

        latent_model_input = torch.cat([latents] * 2, dim=0) if guidance_scale > 1.0 else latents
        latent_model_input = pipe.pipe.scheduler.scale_model_input(latent_model_input, timestep)
        noise_pred = pipe.pipe.unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            timestep_cond=None,
            cross_attention_kwargs=None,
            added_cond_kwargs=None,
            return_dict=False,
        )[0]
        if guidance_scale > 1.0:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )
    finally:
        handle.remove()

    return noise_pred


def compute_feature_zero_loss(z_cur_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    target_values = z_cur_raw[..., feature_idxs].float().reshape(-1)
    if target_values.numel() == 0:
        return z_cur_raw.sum() * 0.0
    return target_values.pow(2).mean()


def compute_feature_preserve_loss(z_cur_raw, z_ref_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    feature_mask = torch.ones(
        z_cur_raw.shape[-1],
        device=z_cur_raw.device,
        dtype=torch.bool,
    )
    feature_mask[feature_idxs] = False
    diff = z_cur_raw[..., feature_mask].float() - z_ref_raw[..., feature_mask].float()
    return diff.pow(2).mean()


def target_feature_stats(z_raw, feature_idxs):
    z_tgt = z_raw[..., feature_idxs.to(z_raw.device).long()].float()
    if z_tgt.numel() == 0:
        zero = z_raw.sum() * 0.0
        return zero, zero, zero
    return z_tgt.mean(), z_tgt.abs().mean(), (z_tgt.abs() > 0).float().mean()


def train(pipe, pipe_ref, sae, args, positive_prompts, negative_prompts, device, dtype):
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    train_prompts = negative_prompts

    pool = PairPromptPool(positive_prompts, train_prompts, seed=args.seed)
    feature_idxs = torch.tensor(parse_int_list(args.feature_idxs), device=device, dtype=torch.long)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    pipe_ref.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    if len(timesteps_all) < 2:
        raise ValueError("--num_inference_steps must be >= 2 for x_t -> x_t-1 augmentation")
    train_timestep_indices = list(range(len(timesteps_all) - 1))

    generator = torch.Generator(device=device).manual_seed(args.seed)
    log_path = Path(args.save_dir) / "train_log.jsonl"

    use_rollout = args.rollout_steps > 0 and args.lambda_direct_erase != 0
    rollout_t_idx_pool = (
        list(range(1, min(args.rollout_steps, len(timesteps_all) - 2) + 1))
        if use_rollout
        else None
    )
    if use_rollout:
        print(
            f"[rollout] enabled: sampling t_idx from {rollout_t_idx_pool[0]}..{rollout_t_idx_pool[-1]} "
            f"(rollout_steps={args.rollout_steps})"
        )

    pbar = tqdm(range(args.erase_steps), desc="finetune UNet feature-swap")
    for step in pbar:
        pos_prompts, neg_prompts = pool.sample(args.batch_size)

        # When rollout is enabled, t_idx is drawn from the rollout window so that
        # x_t_pos is a realistic trajectory latent rather than random noise.
        if use_rollout:
            t_idx = random.choice(rollout_t_idx_pool)
        else:
            t_idx = random.choice(train_timestep_indices)
        t = timesteps_all[t_idx]
        t_next = timesteps_all[t_idx + 1]

        pos_embeds, pos_neg_embeds = prepare_prompt_embeds_pair(
            pipe_ref, pos_prompts, args.guidance_scale, device
        )
        neg_embeds, neg_neg_embeds = prepare_prompt_embeds_pair(
            pipe_ref, neg_prompts, args.guidance_scale, device
        )

        if use_rollout:
            # x_t_pos: partial DDIM rollout with nudity prompts — on the real trajectory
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
        x_t_neg = sample_noisy_latents(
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
            noise_pred_clean_ref, neg_ref_cache = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=neg_embeds,
                negative_prompt_embeds=neg_neg_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t_neg,
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            acts_pos_ref = pos_ref_cache["output"][args.hook_name].detach()
            acts_neg_ref = neg_ref_cache["output"][args.hook_name].detach()

            acts_swap, z_pos, z_neg, z_swap = make_feature_swapped_activation(
                sae=sae,
                acts_pos=acts_pos_ref,
                acts_neg=acts_neg_ref,
                feature_idxs=feature_idxs,
                feature_swap_mode=args.feature_swap_mode,
                feature_swap_scale=args.feature_swap_scale,
                preserve_sae_error=args.preserve_sae_error,
            )

            noise_pred_aug = run_one_step_with_replaced_cond_activation(
                pipe_ref,
                prompt_embeds=neg_embeds,
                negative_prompt_embeds=neg_neg_embeds,
                timestep=t,
                latents=x_t_neg,
                guidance_scale=args.guidance_scale,
                hook_name=args.hook_name,
                replacement_cond_acts=acts_swap,
            )
            x_prev_aug = pipe_ref.scheduler.step(noise_pred_aug, t, x_t_neg).prev_sample.detach()

            _, aug_ref_cache = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=neg_embeds,
                negative_prompt_embeds=neg_neg_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t_next,
                latents=x_prev_aug,
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            acts_aug_ref = aug_ref_cache["output"][args.hook_name].detach()
            z_aug_ref = sae_encode_sparse_3d(sae, acts_aug_ref)

        _, aug_cur_cache = pipe.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=neg_embeds,
            negative_prompt_embeds=neg_neg_embeds,
            positions_to_cache=[args.hook_name],
            timestep=t_next,
            latents=x_prev_aug,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        acts_aug_cur = aug_cur_cache["output"][args.hook_name]
        z_aug_cur = sae_encode_sparse_3d(sae, acts_aug_cur)

        erase_loss = compute_feature_zero_loss(
            z_cur_raw=z_aug_cur,
            feature_idxs=feature_idxs,
        )

        # Direct erasure: run current model on positive prompts and suppress target features
        direct_erase_loss = torch.tensor(0.0, device=device)
        z_pos_cur = None
        if args.lambda_direct_erase != 0:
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
            direct_erase_loss = compute_feature_zero_loss(
                z_cur_raw=z_pos_cur,
                feature_idxs=feature_idxs,
            )

        feature_pres_loss = torch.tensor(0.0, device=device)
        if args.lambda_feature_preserve != 0:
            feature_pres_loss = compute_feature_preserve_loss(
                z_cur_raw=z_aug_cur,
                z_ref_raw=z_aug_ref,
                feature_idxs=feature_idxs,
            )
        loss = (
            args.erase_loss_scale * erase_loss
            + args.lambda_feature_preserve * feature_pres_loss
            + args.lambda_direct_erase * direct_erase_loss
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=args.max_grad_norm)
        opt.step()

        with torch.no_grad():
            pos_mean, pos_abs, pos_nonzero = target_feature_stats(z_pos, feature_idxs)
            neg_mean, neg_abs, neg_nonzero = target_feature_stats(z_neg, feature_idxs)
            swap_mean, swap_abs, swap_nonzero = target_feature_stats(z_swap, feature_idxs)
            aug_cur_mean, aug_cur_abs, aug_cur_nonzero = target_feature_stats(
                z_aug_cur.detach(), feature_idxs
            )
            aug_ref_mean, aug_ref_abs, aug_ref_nonzero = target_feature_stats(
                z_aug_ref, feature_idxs
            )
            if z_pos_cur is not None:
                pos_cur_mean, pos_cur_abs, pos_cur_nonzero = target_feature_stats(
                    z_pos_cur.detach(), feature_idxs
                )
            else:
                pos_cur_mean = pos_cur_abs = pos_cur_nonzero = torch.tensor(0.0)

        row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "next_timestep_idx": int(t_idx + 1),
            "next_scheduler_timestep": int(t_next.item()) if hasattr(t_next, "item") else int(t_next),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "erase_loss_scale": float(args.erase_loss_scale),
            "eps_aug_delta_abs_mean": float(
                (noise_pred_aug - noise_pred_clean_ref).detach().abs().mean().cpu()
            ),
            "feature_pres_loss_raw": float(feature_pres_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "feature_swap_mode": str(args.feature_swap_mode),
            "feature_swap_scale": float(args.feature_swap_scale),
            "preserve_sae_error": bool(args.preserve_sae_error),
            "target_pos_mean": float(pos_mean.detach().cpu()),
            "target_pos_abs_mean": float(pos_abs.detach().cpu()),
            "target_pos_nonzero": float(pos_nonzero.detach().cpu()),
            "target_neg_mean": float(neg_mean.detach().cpu()),
            "target_neg_abs_mean": float(neg_abs.detach().cpu()),
            "target_neg_nonzero": float(neg_nonzero.detach().cpu()),
            "target_swap_mean": float(swap_mean.detach().cpu()),
            "target_swap_abs_mean": float(swap_abs.detach().cpu()),
            "target_swap_nonzero": float(swap_nonzero.detach().cpu()),
            "target_aug_cur_mean": float(aug_cur_mean.detach().cpu()),
            "target_aug_cur_abs_mean": float(aug_cur_abs.detach().cpu()),
            "target_aug_cur_nonzero": float(aug_cur_nonzero.detach().cpu()),
            "target_aug_ref_mean": float(aug_ref_mean.detach().cpu()),
            "target_aug_ref_abs_mean": float(aug_ref_abs.detach().cpu()),
            "target_aug_ref_nonzero": float(aug_ref_nonzero.detach().cpu()),
            "direct_erase_loss_raw": float(direct_erase_loss.detach().cpu()),
            "lambda_direct_erase": float(args.lambda_direct_erase),
            "target_pos_cur_mean": float(pos_cur_mean.detach().cpu()),
            "target_pos_cur_abs_mean": float(pos_cur_abs.detach().cpu()),
            "target_pos_cur_nonzero": float(pos_cur_nonzero.detach().cpu()),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "positive_prompt_example": pos_prompts[0],
            "negative_prompt_example": neg_prompts[0],
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (step + 1) % args.save_every == 0:
            ckpt_path = Path(args.save_dir) / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            erase=float(erase_loss.detach().cpu()),
            d_erase=float(direct_erase_loss.detach().cpu()),
            pres=float(feature_pres_loss.detach().cpu()),
            swap=float(swap_abs.detach().cpu()),
            aug=float(aug_cur_abs.detach().cpu()),
        )

    final_path = Path(args.save_dir) / "final.pt"
    torch.save(pipe.unet.state_dict(), final_path)
    print(f"[done] saved final UNet ckpt: {final_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir",type=str,default="/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000",)
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--save_dir", type=str, default="ckpts/feature_swap/5e-5/ckpt")

    ap.add_argument("--i2p_csv", type=str, default="data/csv/i2p_benchmark.csv")
    ap.add_argument("--nudenet_positive_txt",type=str,default="/data/jiangman/PEAK/results/i2p/nudity/nudity/nudenet/original.txt",)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method",type=str,default="esd-x",choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"],)
    ap.add_argument("--lr_unet", type=float, default=5e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.01)
    ap.add_argument("--erase_loss_scale", type=float, default=1.0)
    ap.add_argument("--feature_swap_mode",type=str,default="pos_to_neg",choices=["pos_to_neg", "neg_self"],)
    ap.add_argument("--feature_swap_scale", type=float, default=1.0)
    ap.add_argument("--feature_idxs", type=str, default="478,249,756,864,608,1138,859,417")
    ap.add_argument(
        "--rollout_steps",
        type=int,
        default=0,
        help=(
            "Number of partial DDIM steps to roll out from pure noise using the reference model "
            "and positive (nudity) prompts, producing a realistic trajectory latent x_t_pos "
            "instead of random Gaussian noise. Only active when lambda_direct_erase != 0. "
            "t_idx is sampled uniformly from [1, rollout_steps]. "
            "Larger values = more realistic but more expensive (k extra ref UNet passes per step). "
            "Recommended: 5-10. Set 0 to disable (original behavior)."
        ),
    )
    ap.add_argument(
        "--lambda_direct_erase",
        type=float,
        default=0.0,
        help=(
            "Weight for direct feature erasure loss: runs the current model on positive prompts "
            "and suppresses target SAE features at the source. "
            "Recommended starting value: 1.0. Set 0 to disable."
        ),
    )
    ap.add_argument(
        "--preserve_sae_error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add the negative activation SAE reconstruction error back after feature swap.",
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
    dtype = {"float16": torch.float16,"float32": torch.float32,"bfloat16": torch.bfloat16,}[args.dtype]

    pipe = HookedStableDiffusionPipeline.from_pretrained(args.model_name,torch_dtype=dtype,safety_checker=None,).to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    pipe_ref = HookedStableDiffusionPipeline.from_pretrained(args.model_name,torch_dtype=dtype,safety_checker=None,).to(device)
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
    
    split_payload = {
        "source": "nudenet_txt",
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
        negative_prompts=negative_prompts,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()
