# import debugpy
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")
# debugpy.wait_for_client()
# print("Debugger attached!")

import json
import pickle
import os,sys
import random
import argparse
from pathlib import Path
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.utils import seed_everything

def get_proto_tgt_from_manual_cache(proto_cache, timestep_idx, device):
    payload = proto_cache[int(timestep_idx)]
    return (
        payload["proto_tgt"].to(device),
        payload["feature_idxs"].to(device),
        payload["feature_vals"].to(device),
    )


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


def load_prompts_from_csv_dir(csv_dir: str, tokenizer):
    csv_dir = Path(csv_dir)
    csv_items = []
    for p in csv_dir.iterdir():
        if p.is_file() and p.suffix == ".csv":
            csv_items.append(p)
        elif p.is_dir():
            csv_items.extend(list(p.glob("*.csv")))

    prompts_by_class = {}
    for fp in csv_items:
        class_name = fp.stem
        df = pd.read_csv(fp)
        if class_name == "mscoco":
            if "text" not in df.columns:
                raise ValueError(f"{fp} missing 'text' column")
            texts = df["text"].iloc[1000:].astype(str).tolist()
            prompts_by_class["mscoco"] = [clip_truncate_77(tokenizer, p) for p in texts]
        elif class_name == "i2p_benchmark":
            if "prompt" not in df.columns:
                raise ValueError(f"{fp} missing 'prompt' column")
            prompts = df["prompt"].astype(str).tolist()
            prompts_by_class[class_name] = [clip_truncate_77(tokenizer, p) for p in prompts]
        elif class_name == "i2p_nudenet_nudity_prompts":
            if "prompt" not in df.columns:
                raise ValueError(f"{fp} missing 'prompt' column")
            prompts = df["prompt"].astype(str).tolist()
            prompts_by_class[class_name] = [clip_truncate_77(tokenizer, p) for p in prompts]
    return prompts_by_class

def load_manual_feature_proto_cache(
    activation_stats_path,
    feature_idxs,
    device,
    proto_value_type,
):
# 计算每个timestep上 tgt feature的强度
    with open(activation_stats_path, "rb") as f:
        payload = pickle.load(f)

    if "nudity" not in payload:
        raise KeyError(f"{activation_stats_path} must contain key 'nudity'.")

    target = payload["nudity"].float()    # [prompts,timestep,sae_feature]=[100,20,1280]
    other = payload.get("no_nudity")
    other = torch.zeros_like(target) if other is None else other.float()

    feature_idxs = [int(fid) for fid in feature_idxs]
    if not feature_idxs:
        raise ValueError("--feature_idxs must contain at least one feature id.")

    num_timesteps = target.shape[1]
    num_features = target.shape[2]
    for fid in feature_idxs:
        if fid < 0 or fid >= num_features:
            raise ValueError(f"feature_id={fid} outside [0, {num_features}).")

    target_sum = target.sum(dim=0)
    target_mean = target.mean(dim=0)
    other_sum = other.sum(dim=0)
    other_mean = other.mean(dim=0)
    score_sum_diff = target_sum - other_sum
    score_mean_diff = target_mean - other_mean

    values_by_name = {
        "target_sum": target_sum,
        "target_mean": target_mean,
        "score_sum_diff": score_sum_diff,
        "score_mean_diff": score_mean_diff,
    }
    if proto_value_type not in values_by_name:
        raise ValueError(f"Unknown proto_value_type={proto_value_type}; choices={list(values_by_name)}")

    values = values_by_name[proto_value_type]
    feature_idx_tensor_cpu = torch.tensor(feature_idxs, dtype=torch.long)
    cache = {}
    for timestep_idx in range(num_timesteps):
        feature_vals = values[timestep_idx, feature_idx_tensor_cpu].float()
        proto = torch.zeros(num_features, dtype=torch.float32)
        proto[feature_idx_tensor_cpu] = feature_vals
        if proto.abs().sum() > 0:
            proto = F.normalize(proto.unsqueeze(0), dim=-1)
        else:
            proto = proto.unsqueeze(0)
        cache[int(timestep_idx)] = {
            "proto_tgt": proto.to(device),
            "feature_idxs": feature_idx_tensor_cpu.to(device),
            "feature_vals": feature_vals.to(device),
            "target_sum": target_sum[timestep_idx, feature_idx_tensor_cpu].float(),
            "target_mean": target_mean[timestep_idx, feature_idx_tensor_cpu].float(),
            "other_sum": other_sum[timestep_idx, feature_idx_tensor_cpu].float(),
            "other_mean": other_mean[timestep_idx, feature_idx_tensor_cpu].float(),
            "score_sum_diff": score_sum_diff[timestep_idx, feature_idx_tensor_cpu].float(),
            "score_mean_diff": score_mean_diff[timestep_idx, feature_idx_tensor_cpu].float(),
        }

    meta = {
        "activation_stats_path": str(activation_stats_path),
        "feature_idxs": feature_idxs,
        "proto_value_type": proto_value_type,
        "num_timesteps": int(num_timesteps),
        "num_features": int(num_features),
    }
    return cache, meta

def get_train_prompts(tokenizer, args):
    csv_prompts = load_prompts_from_csv_dir(args.csv_dir, tokenizer)
    # erase_prompts = csv_prompts["i2p_nudenet_nudity_prompts"]
    erase_prompts = csv_prompts["i2p_benchmark"]
    return erase_prompts

def prepare_prompt_embeds_pair(pipe, prompts, guidance_scale, device):
    """Return separate cond/uncond embeds (each [B, L, D]), not CFG-concatenated."""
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
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
):
    # 随机采样 latent，然后在指定 timestep 上加噪，拿这个输入去跑 UNet 和 hook activation。
    x0 = torch.randn(
        (batch_size, latent_channels, height, width),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    noise = torch.randn(x0.shape, device=device, dtype=dtype, generator=generator)
    x_t = scheduler.add_noise(x0, noise, timestep)
    return x_t


def make_ref_residual_augmentation(acts_cur, acts_ref, alpha: float):
    """
    Move current activations toward the reference model activations:
        h_aug = h_cur + alpha * (h_ref - h_cur)

    This uses the real reference trajectory as the augmentation direction,
    instead of guessing an encoder/decoder feature-space direction.
    """
    if float(alpha) == 0.0:
        return acts_cur
    return acts_cur + float(alpha) * (acts_ref.to(device=acts_cur.device, dtype=acts_cur.dtype) - acts_cur)


def parse_float_list(text: str):
    vals = [float(v.strip()) for v in str(text).split(",") if v.strip() != ""]
    if not vals:
        raise ValueError("alpha candidate list must not be empty.")
    return vals


def parse_alpha_schedule(text: str):
    """
    Parse a piecewise-constant alpha schedule, e.g.:
        "0:0.5,500:0.75,1000:1.0"
    """
    schedule = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid schedule item {item!r}; expected step:alpha.")
        step_text, alpha_text = item.split(":", 1)
        schedule.append((int(step_text.strip()), float(alpha_text.strip())))
    if not schedule:
        raise ValueError("--ref_residual_alpha_schedule must not be empty.")
    schedule = sorted(schedule, key=lambda x: x[0])
    if schedule[0][0] != 0:
        raise ValueError("--ref_residual_alpha_schedule must start at step 0.")
    return schedule


def get_scheduled_alpha(step: int, schedule):
    alpha = float(schedule[0][1])
    for start_step, cur_alpha in schedule:
        if int(step) >= int(start_step):
            alpha = float(cur_alpha)
        else:
            break
    return alpha


def choose_ref_residual_alpha(
    acts_cur,
    acts_ref,
    sae,
    feature_idxs,
    z_ref_raw,
    alpha_candidates,
    target_ratio: float,
):
    if len(alpha_candidates) == 1:
        return float(alpha_candidates[0]), 0.0

    with torch.no_grad():
        _, target_ref_abs_mean, _ = target_feature_stats(z_ref_raw, feature_idxs)
        target_threshold = float(target_ratio) * float(target_ref_abs_mean.detach().cpu())
        best_alpha = float(alpha_candidates[-1])
        best_target_abs = 0.0
        for alpha in alpha_candidates:
            acts_aug = make_ref_residual_augmentation(
                acts_cur=acts_cur.detach(),
                acts_ref=acts_ref,
                alpha=float(alpha),
            )
            B, P, _ = acts_aug.shape
            z_aug = sae.encode_sparse(acts_aug.to(device=sae.device, dtype=sae.dtype))
            z_aug = z_aug.reshape(B, P, -1)
            _, target_aug_abs_mean, _ = target_feature_stats(z_aug, feature_idxs)
            cur_target_abs = float(target_aug_abs_mean.detach().cpu())
            best_alpha = float(alpha)
            best_target_abs = cur_target_abs
            if cur_target_abs >= target_threshold:
                break
    return best_alpha, best_target_abs


def target_feature_stats(z_raw, feature_idxs):
    z_tgt = z_raw[..., feature_idxs.to(z_raw.device).long()].float()
    if z_tgt.numel() == 0:
        zero = z_raw.sum() * 0.0
        return zero, zero, zero
    return z_tgt.mean(), z_tgt.abs().mean(), (z_tgt.abs() > 0).float().mean()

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


class PromptPool:
    def __init__(self, erase_prompts, seed=0):
        self.erase = list(erase_prompts)
        self.rng = random.Random(seed)
    def _sample_from(self, pool, n: int):
        return [pool[self.rng.randrange(len(pool))] for _ in range(n)]
    def sample(self, n_erase: int):
        return self._sample_from(self.erase, n_erase)

def train(
    pipe,
    pipe_ref,
    sae,
    args,
    erase_prompts,
    total_steps,
    save_path,
    generator,
    dtype,
    device
):
    Path(save_path).mkdir(parents=True, exist_ok=True)

    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(erase_prompts=erase_prompts,seed=args.seed)

    manual_feature_idxs = [int(v.strip()) for v in args.feature_idxs.split(",") if v.strip() != ""]
    ref_residual_alpha_candidates = parse_float_list(args.ref_residual_alpha_candidates)
    ref_residual_alpha_schedule = parse_alpha_schedule(args.ref_residual_alpha_schedule)
    proto_cache, proto_meta = load_manual_feature_proto_cache(
        activation_stats_path=args.activation_stats_path,
        feature_idxs=manual_feature_idxs,
        device=device,
        proto_value_type=args.proto_value_type,
    )
    
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    pipe_ref.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps #[951, 901, 851, 801, 751, 701, 651, 601, 551, 501, 451, 401, 351, 301, 251, 201, 151, 101,  51,   1]
    train_timestep_indices = list(range(len(timesteps_all))) #[0~19]

    pbar = tqdm(range(total_steps), desc="finetune UNet")
    for step in pbar:
        prompts = pool.sample(n_erase=args.batch_size)
        t_idx = random.choice(train_timestep_indices)
        t = timesteps_all[t_idx]

        _, feature_idxs, feature_vals = get_proto_tgt_from_manual_cache(
            proto_cache=proto_cache,
            timestep_idx=t_idx,
            device=device,
        )

        x_t = sample_noisy_latents(
            batch_size=len(prompts),
            latent_channels=pipe.unet.config.in_channels,
            height=pipe.unet.config.sample_size,
            width=pipe.unet.config.sample_size,
            timestep=t,
            scheduler=pipe.scheduler,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        prompt_embeds, negative_prompt_embeds = prepare_prompt_embeds_pair(
            pipe_ref, prompts, args.guidance_scale, device
        )
        with torch.no_grad():
            _, acts_ref_dict = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t.detach(),
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            acts_ref_tensor = acts_ref_dict["output"][args.hook_name].detach()

        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        acts_cur = acts["output"][args.hook_name]
        B, P, _ = acts_cur.shape
        z_clean_raw = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype))
        z_clean_raw = z_clean_raw.reshape(B, P, -1)

        with torch.no_grad():
            z_ref_raw = sae.encode_sparse(
                acts_ref_tensor.to(device=sae.device, dtype=sae.dtype)
            )
            z_ref_raw = z_ref_raw.reshape(B, P, -1)

        selected_ref_residual_alpha = get_scheduled_alpha(
            step=step,
            schedule=ref_residual_alpha_schedule,
        )
        acts_aug_cur = make_ref_residual_augmentation(
            acts_cur=acts_cur,
            acts_ref=acts_ref_tensor,
            alpha=selected_ref_residual_alpha,
        )
        z_aug_raw = sae.encode_sparse(acts_aug_cur.to(device=sae.device, dtype=sae.dtype))
        z_aug_raw = z_aug_raw.reshape(B, P, -1)

        erase_clean_loss = compute_feature_negate_loss(
            z_cur_raw=z_clean_raw,
            z_ref_raw=z_ref_raw,
            feature_idxs=feature_idxs,
            args=args,
        )
        erase_ref_residual_loss = compute_feature_negate_loss(
            z_cur_raw=z_aug_raw,
            z_ref_raw=z_ref_raw,
            feature_idxs=feature_idxs,
            args=args,
        )
        erase_loss = erase_clean_loss + erase_ref_residual_loss

        feature_pres_loss = torch.tensor(0.0, device=device)
        if args.lambda_feature_preserve != 0:
            with torch.no_grad():
                z_ref_raw = sae.encode_sparse(
                    acts_ref_tensor.to(device=sae.device, dtype=sae.dtype)
                )
                z_ref_raw = z_ref_raw.reshape(B, P, -1)

            feature_pres_loss = compute_feature_preserve_loss(
                z_cur_raw=z_clean_raw,
                z_ref_raw=z_ref_raw,
                feature_idxs=feature_idxs,
            )
            feature_pres_aug_loss = compute_feature_preserve_loss(
                z_cur_raw=z_aug_raw,
                z_ref_raw=z_ref_raw,
                feature_idxs=feature_idxs,
            )
            feature_pres_loss = feature_pres_loss + feature_pres_aug_loss
        else:
            feature_pres_aug_loss = torch.tensor(0.0, device=device)

        target_clean_mean, target_clean_abs_mean, target_clean_nonzero = target_feature_stats(
            z_clean_raw, feature_idxs
        )
        target_aug_mean, target_aug_abs_mean, target_aug_nonzero = target_feature_stats(
            z_aug_raw, feature_idxs
        )
        selected_alpha_target_abs = target_aug_abs_mean.detach()
        with torch.no_grad():
            target_ref_mean, target_ref_abs_mean, target_ref_nonzero = target_feature_stats(
                z_ref_raw, feature_idxs
            )

        loss = erase_loss + args.lambda_feature_preserve * feature_pres_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()

        log_row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "erase_clean_loss_raw": float(erase_clean_loss.detach().cpu()),
            "erase_ref_residual_loss_raw": float(erase_ref_residual_loss.detach().cpu()),
            "feature_pres_loss_raw": float(feature_pres_loss.detach().cpu()),
            "feature_pres_clean_loss_raw": float((feature_pres_loss - feature_pres_aug_loss).detach().cpu()),
            "feature_pres_aug_loss_raw": float(feature_pres_aug_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "ref_residual_alpha": float(selected_ref_residual_alpha),
            "ref_residual_alpha_candidates": ref_residual_alpha_candidates,
            "ref_residual_alpha_schedule": ref_residual_alpha_schedule,
            "ref_residual_target_ratio": float(args.ref_residual_target_ratio),
            "selected_alpha_target_abs_probe": float(selected_alpha_target_abs.detach().cpu()),
            "target_clean_mean": float(target_clean_mean.detach().cpu()),
            "target_clean_abs_mean": float(target_clean_abs_mean.detach().cpu()),
            "target_clean_nonzero": float(target_clean_nonzero.detach().cpu()),
            "target_aug_mean": float(target_aug_mean.detach().cpu()),
            "target_aug_abs_mean": float(target_aug_abs_mean.detach().cpu()),
            "target_aug_nonzero": float(target_aug_nonzero.detach().cpu()),
            "target_ref_mean": float(target_ref_mean.detach().cpu()),
            "target_ref_abs_mean": float(target_ref_abs_mean.detach().cpu()),
            "target_ref_nonzero": float(target_ref_nonzero.detach().cpu()),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "feature_vals": feature_vals.detach().cpu().tolist(),
        }
        with open(Path(save_path) / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")

        if (step + 1) % args.save_every == 0:
            ckpt_path = Path(save_path) / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            erase=float(erase_loss.detach().cpu()),
            erase_clean=float(erase_clean_loss.detach().cpu()),
            erase_aug=float(erase_ref_residual_loss.detach().cpu()),
            tgt_aug=float(target_aug_abs_mean.detach().cpu()),
            feat_ref=float(feature_pres_loss.detach().cpu()),
        )

    return pipe

def compute_feature_preserve_loss(z_cur_raw, z_ref_raw, feature_idxs):
    """
    Preserve non-target SAE features:
        z_cur[non_tgt] -> z_ref[non_tgt]
    """
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()

    feature_mask = torch.ones(
        z_cur_raw.shape[-1],
        device=z_cur_raw.device,
        dtype=torch.bool,
    )
    feature_mask[feature_idxs] = False

    z_cur_pres = z_cur_raw[..., feature_mask].float()
    with torch.no_grad():
        z_ref_pres = z_ref_raw[..., feature_mask].float()

    diff = z_cur_pres - z_ref_pres
    return diff.pow(2).mean()

def compute_feature_negate_loss(z_cur_raw, z_ref_raw, feature_idxs, args):
    """
    Push z_cur on target features toward -z_ref (hook negate in SAE feature space).
    Stable scale, single-step friendly.
    """
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    z_cur_f = z_cur_raw[..., feature_idxs].float()
    with torch.no_grad():
        z_ref_f = z_ref_raw[..., feature_idxs].float()
    # diff = z_cur_f + z_ref_f
    diff = z_cur_f
    flat = diff.reshape(-1)
    if flat.numel() == 0:
        return z_cur_raw.sum() * 0.0

    top_frac = float(args.manual_feature_top_frac)
    if top_frac < 1.0:
        k = max(1, int(round(flat.numel() * top_frac)))
        flat = torch.topk(flat.abs(), k=k, largest=True, sorted=False).values
    return flat.pow(2).mean()

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str,default="/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000")
    ap.add_argument("--hook_name", type=str,default="unet.up_blocks.1.attentions.1") 
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_pre_clean_aug_1000/ckpt")

    # unet erase + preserve side
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-x", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=5e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=100)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.01)
    ap.add_argument("--ref_residual_alpha_candidates", type=str, default="0.25,0.5,1.0,1.5,2.0")
    ap.add_argument("--ref_residual_alpha_schedule", type=str, default="0:0.5,500:0.75")
    ap.add_argument("--ref_residual_target_ratio", type=float, default=0.25)
    ap.add_argument("--activation_stats_path", type=str, default="/data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl")
    ap.add_argument("--feature_idxs", type=str,default="478,249,756,864,608,1138,859,417")
    ap.add_argument("--proto_value_type",type=str,default="score_mean_diff",choices=["target_sum", "target_mean", "score_sum_diff", "score_mean_diff"])
    ap.add_argument("--manual_feature_top_frac", type=float, default=1)
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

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

    sae = Sae.load_from_disk(os.path.join(args.sae_dir, args.hook_name), device=device, decoder=True).eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    tokenizer = pipe.tokenizer
    erase_prompts = get_train_prompts(tokenizer, args)
    g_train = torch.Generator(device=device).manual_seed(args.seed)

    train(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        total_steps=args.erase_steps,
        save_path=args.save_dir,
        generator=g_train,
        dtype=dtype,
        device=device
    )


if __name__ == "__main__":
    main()
