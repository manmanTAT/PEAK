# import debugpy

# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")
# debugpy.wait_for_client()
# print("Debugger attached!")

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from fine_tune_topk import (
    PromptPool,
    compute_erase_loss,
    compute_preserve_loss,
    get_target_type,
    get_train_prompts,
    make_position_masks,
    parse_int_list,
    sample_noisy_latents,
    set_trainable_unet_params,
)
from utils.utils import seed_everything


def load_manual_feature_proto_cache(
    activation_stats_path,
    feature_idxs,
    device,
    proto_value_type,
    lambda_other,
):
    with open(activation_stats_path, "rb") as f:
        payload = pickle.load(f)

    if "nudity" not in payload:
        raise KeyError(f"{activation_stats_path} must contain key 'nudity'.")

    target = payload["nudity"].float()    # [prompts,timestep,sae_feature]=[100,20,1280]
    other = payload.get("no_nudity")
    other = torch.zeros_like(target) if other is None else other.float()

    if target.dim() != 3:
        raise ValueError(f"Expected nudity tensor [N,T,F], got {tuple(target.shape)}")
    if other.shape != target.shape:
        raise ValueError(f"no_nudity shape {tuple(other.shape)} != nudity {tuple(target.shape)}")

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
    score_sum_diff = target_sum - float(lambda_other) * other_sum
    score_mean_diff = target_mean - float(lambda_other) * other_mean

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
        "lambda_other": float(lambda_other),
        "num_timesteps": int(num_timesteps),
        "num_features": int(num_features),
    }
    return cache, meta


def get_proto_tgt_from_manual_cache(proto_cache, timestep_idx, device):
    payload = proto_cache[int(timestep_idx)]
    return (
        payload["proto_tgt"].to(device),
        payload["feature_idxs"].to(device),
        payload["feature_vals"].to(device),
    )


def compute_manual_feature_preserve_loss(z_cur_raw, z_ref_raw, preserve_mask_pos, feature_idxs, args):
    if preserve_mask_pos.sum() == 0:
        return z_cur_raw.sum() * 0.0

    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    zc_all = z_cur_raw[preserve_mask_pos].float()
    zr_all = z_ref_raw[preserve_mask_pos].float()

    if args.preserve_feature_mode == "target_only":
        idx = feature_idxs
        zc = zc_all[:, idx]
        zr = zr_all[:, idx]

    elif args.preserve_feature_mode == "non_target":
        mask = torch.ones(zc_all.shape[-1], device=zc_all.device, dtype=torch.bool)
        mask[feature_idxs] = False
        zc = zc_all[:, mask]
        zr = zr_all[:, mask]

    elif args.preserve_feature_mode == "all":
        zc = zc_all
        zr = zr_all

    else:
        raise ValueError(f"Unknown preserve_feature_mode={args.preserve_feature_mode}")

    return F.mse_loss(zc, zr)

def build_decoder_projection_direction(acts_cur, sae, feature_idxs, feature_vals):
    feature_idxs = feature_idxs.to(sae.W_dec.device).long()
    decoder_dirs = sae.W_dec[feature_idxs].float()
    decoder_dirs = F.normalize(decoder_dirs, dim=-1, eps=1e-6)

    weights = feature_vals.to(decoder_dirs.device).float().clamp_min(0)
    if weights.abs().sum() > 0:
        weights = weights / (weights.sum() + 1e-8)
    else:
        weights = torch.ones_like(weights) / max(int(weights.numel()), 1)

    direction = (weights.unsqueeze(1) * decoder_dirs).sum(dim=0)
    return F.normalize(direction, dim=0, eps=1e-6).to(device=acts_cur.device, dtype=torch.float32)


def project_acts_on_decoder_direction(acts, sae, direction):
    acts_flat = acts.reshape(-1, acts.shape[-1]).float()
    b_dec = sae.b_dec.to(device=acts.device, dtype=torch.float32)
    return (acts_flat - b_dec) @ direction


def select_top_projection_positions(values, ranking_values, top_frac):
    if values.numel() == 0:
        return values
    top_frac = float(top_frac)
    if top_frac <= 0 or top_frac > 1:
        raise ValueError(f"decoder_projection_top_frac must be in (0, 1], got {top_frac}")
    if top_frac >= 1:
        return values

    k = max(1, int(round(values.numel() * top_frac)))
    top_idx = torch.topk(ranking_values.detach().float(), k=k, largest=True, sorted=False).indices
    return values[top_idx]


def compute_decoder_projection_erase_loss(acts_cur, acts_ref, sae, erase_mask_pos, feature_idxs, feature_vals, args):

    direction = build_decoder_projection_direction(acts_cur, sae, feature_idxs, feature_vals)
    proj = project_acts_on_decoder_direction(acts_cur, sae, direction)
    erase_pos = erase_mask_pos.squeeze(1) > 0.5
    selected = proj[erase_pos]
    if selected.numel() == 0:
        return acts_cur.sum() * 0.0

    selected = select_top_projection_positions(
        values=selected,
        ranking_values=selected,
        top_frac=args.decoder_projection_top_frac,
    )
    return F.relu(selected + args.decoder_projection_margin).mean()


def train_manual(
    pipe,
    pipe_ref,
    sae,
    args,
    erase_prompts,
    preserve_prompts,
    total_steps,
    save_path,
    generator,
):
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        seed=args.seed,
    )

    manual_feature_idxs = parse_int_list(args.feature_idxs)
    proto_cache, proto_meta = load_manual_feature_proto_cache(
        activation_stats_path=args.activation_stats_path,
        feature_idxs=manual_feature_idxs,
        device=device,
        proto_value_type=args.proto_value_type,
        lambda_other=args.lambda_other,
    )

    with open(save_path / "manual_feature_proto_meta.json", "w", encoding="utf-8") as f:
        json.dump(proto_meta, f, indent=2, ensure_ascii=False)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    train_timestep_indices = list(range(len(timesteps_all)))

    if len(train_timestep_indices) > proto_meta["num_timesteps"]:
        raise ValueError(
            f"num_inference_steps={len(train_timestep_indices)} exceeds activation stats "
            f"timesteps={proto_meta['num_timesteps']}"
        )

    H = pipe.unet.config.sample_size
    W = pipe.unet.config.sample_size
    latent_channels = pipe.unet.config.in_channels

    pbar = tqdm(range(total_steps), desc="finetune UNet manual features")

    for step in pbar:
        n_erase = int(round(args.batch_size * args.erase_ratio))
        n_preserve = args.batch_size - n_erase
        prompts, erase_mask_batch = pool.sample(n_erase=n_erase, n_preserve=n_preserve)
        erase_mask_batch = erase_mask_batch.to(device)
        preserve_idx_batch = torch.where(erase_mask_batch < 0.5)[0]

        t_idx = random.choice(train_timestep_indices)
        t = timesteps_all[t_idx]

        proto_tgt, feature_idxs, feature_vals = get_proto_tgt_from_manual_cache(
            proto_cache=proto_cache,
            timestep_idx=t_idx,
            device=device,
        )

        x_t = sample_noisy_latents(
            batch_size=len(prompts),
            latent_channels=latent_channels,
            height=H,
            width=W,
            timestep=t,
            scheduler=pipe.scheduler,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=prompts,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        acts_cur = acts["output"][args.hook_name]
        z_cur_raw = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype))
        z_cur = F.normalize(z_cur_raw, dim=-1, eps=1e-6)
        B, P, _ = acts_cur.shape # [batch_size,16*16,sae_feature] = [8, 256, 1280]
        erase_mask_pos, preserve_mask_pos = make_position_masks(erase_mask_batch, P)
        erase_mask_pos = erase_mask_pos.to(device=z_cur.device, dtype=z_cur.dtype)
        preserve_mask_pos = preserve_mask_pos.to(device=z_cur.device)

        pres_loss = torch.tensor(0.0, device=device)
        feature_pres_loss = torch.tensor(0.0, device=device)
        acts_ref = None
        z_ref_raw = None
        needs_ref = (preserve_idx_batch.numel() > 0 and n_preserve > 0 and args.lambda_feature_preserve != 0)
        if needs_ref:
            with torch.no_grad():
                _, acts_ref = pipe_ref.run_with_cache_grad_one_step(
                    prompt=prompts,
                    positions_to_cache=[args.hook_name],
                    timestep=t,
                    latents=x_t.detach(),
                    guidance_scale=args.guidance_scale,
                    unconditional=False,
                )
                acts_ref = acts_ref["output"][args.hook_name]
                z_ref_raw = sae.encode_sparse(acts_ref.to(device=sae.device, dtype=sae.dtype))
                z_ref = F.normalize(z_ref_raw, dim=-1, eps=1e-6)
                
        sim = z_cur @ proto_tgt.T
        if args.erase_loss_type == "decoder_projection":
            erase_loss = compute_decoder_projection_erase_loss(
                acts_cur=acts_cur,
                acts_ref=acts_ref,
                sae=sae,
                erase_mask_pos=erase_mask_pos,
                feature_idxs=feature_idxs,
                feature_vals=feature_vals,
                args=args,
            )
        else:
            erase_loss = compute_erase_loss(sim, erase_mask_pos, args.erase_loss_type, args.erase_margin)

        if preserve_idx_batch.numel() > 0 and n_preserve > 0:
            if args.lambda_feature_preserve != 0:
                feature_pres_loss = compute_manual_feature_preserve_loss(
                    z_cur_raw=z_cur_raw,
                    z_ref_raw=z_ref_raw,
                    preserve_mask_pos=preserve_mask_pos,
                    feature_idxs=feature_idxs,
                    args=args,
                )

        loss = (
            erase_loss
            + args.lambda_feature_preserve * feature_pres_loss
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        log_row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "pres_loss_raw": float(pres_loss.detach().cpu()),
            "feature_pres_loss_raw": float(feature_pres_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "sim_on_erase": float(sim[erase_mask_pos.squeeze(1) > 0.5].detach().mean().cpu()) if (erase_mask_pos.squeeze(1) > 0.5).any() else None,
            "sim_on_preserve": float(sim[preserve_mask_pos].detach().mean().cpu()) if preserve_mask_pos.any() else None,
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "feature_vals": feature_vals.detach().cpu().tolist(),
            "proto_value_type": args.proto_value_type,
        }
        with open(save_path / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")

        if (step + 1) % args.save_every == 0:
            ckpt_path = save_path / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            loss=float(loss.detach().cpu()),
            erase=float(erase_loss.detach().cpu()),
            ref=float(pres_loss.detach().cpu()),
            feat_ref=float(feature_pres_loss.detach().cpu()),
            t=int(t_idx),
        )

    torch.save(pipe.unet.state_dict(), save_path / "final_unet.pt")
    return pipe


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="../model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str, default="")
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")
    ap.add_argument("--save_dir", type=str, required=True)

    ap.add_argument("--feature_idxs", type=str, required=True, help="Manual feature ids, e.g. 196 or 196,7800.")
    ap.add_argument("--activation_stats_path", type=str, required=True)
    ap.add_argument(
        "--proto_value_type",
        type=str,
        default="target_sum",
        choices=["target_sum", "target_mean", "score_sum_diff", "score_mean_diff"],
    )
    ap.add_argument("--lambda_other", type=float, default=1.0)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--erase_ratio", type=float, default=0.5)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-u", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=2e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=2000)
    ap.add_argument("--save_every", type=int, default=100)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.001)
    ap.add_argument("--feature_preserve_eps", type=float, default=1e-6)
    ap.add_argument("--preserve_loss_type", type=str, default="mse", choices=["mse", "cosine", "feature_mse"])
    ap.add_argument(
        "--erase_loss_type",
        type=str,
        default="mean_sim",
        choices=["mean_sim", "margin", "top_position_sim", "decoder_projection"],
    )
    ap.add_argument("--erase_margin", type=float, default=0.0)
    ap.add_argument("--decoder_projection_margin", type=float, default=0.0)
    ap.add_argument("--decoder_projection_top_frac", type=float, default=1.0)
    ap.add_argument("--preserve_feature_mode", type=str, default="all", choices=["all", "non_target", "target_only"])
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    pipe_ref = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe_ref.vae.to("cpu")
    pipe_ref.set_progress_bar_config(disable=True)
    pipe_ref.unet.eval()
    for p in pipe_ref.unet.parameters():
        p.requires_grad_(False)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
        pipe_ref.unet.enable_xformers_memory_efficient_attention()

    sae = Sae.load_from_disk(
        os.path.join(args.sae_dir, args.hook_name),
        device=device,
        decoder=True,
    ).eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    tokenizer = pipe.tokenizer
    target_type = get_target_type(args.target_concept)
    erase_prompts, preserve_prompts = get_train_prompts(target_type, args.target_concept, tokenizer, args)
    g_train = torch.Generator(device=device).manual_seed(args.seed)

    train_manual(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        total_steps=args.erase_steps,
        save_path=args.save_dir,
        generator=g_train,
    )


if __name__ == "__main__":
    main()
"""
CUDA_VISIBLE_DEVICES=4 python scripts/fine_tune_manual_features_all_timesteps.py \
  --sae_dir sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --model_name ../model/stable-diffusion-v1-4 \
  --target_concept nudity \
  --csv_dir data/csv \
  --hook_name unet.up_blocks.1.attentions.1 \
  --feature_idxs 608,1138,859 \
  --activation_stats_path sae-activations/nudity/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/nudity_pair_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl \
  --proto_value_type score_mean_diff \
  --unet_train_method esd-x \
  --lr_unet 2e-5 \
  --erase_loss_type decoder_projection \
  --decoder_projection_top_frac 0.05 \
  --lambda_feature_preserve 0.5 \
  --erase_steps 2000 \
  --save_dir ckpts/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.5/top_0.05
"""
