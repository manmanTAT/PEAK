import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import List

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.template import template_dict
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


def unique_list(xs: List[str]) -> List[str]:
    out = []
    seen = set()
    for x in xs:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def parse_int_list(x: str) -> List[int]:
    return [int(v.strip()) for v in str(x).split(",") if v.strip() != ""]


def sample_noisy_latents(
    batch_size,
    latent_channels,
    height,
    width,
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
    def __init__(self, prompts, seed=0):
        self.prompts = unique_list(list(prompts))
        self.rng = random.Random(seed)
        if len(self.prompts) == 0:
            raise ValueError("prompts must not be empty")

    def sample(self, n: int):
        return [self.prompts[self.rng.randrange(len(self.prompts))] for _ in range(n)]


def load_unet_checkpoint(unet, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "unet" in state:
        state = state["unet"]
    missing, unexpected = unet.load_state_dict(state, strict=False)
    print(f"[init] loaded UNet ckpt: {ckpt_path}")
    print(f"[init] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if unexpected:
        print(f"[init] first unexpected keys: {unexpected[:5]}")
    if missing:
        print(f"[init] first missing keys: {missing[:5]}")


def add_placeholder_token(pipe, placeholder_token, initializer_token, device):
    tokenizer = pipe.tokenizer
    num_added = tokenizer.add_tokens([placeholder_token])
    if num_added != 1:
        raise ValueError(f"Token '{placeholder_token}' already exists; use a different token.")
    pipe.text_encoder.resize_token_embeddings(len(tokenizer))

    init_ids = tokenizer.encode(initializer_token, add_special_tokens=False)
    if len(init_ids) == 0:
        raise ValueError(f"initializer_token={initializer_token!r} produced no token ids.")
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_token)
    with torch.no_grad():
        emb = pipe.text_encoder.get_input_embeddings().weight
        emb[placeholder_id] = emb[init_ids[0]].clone()
    return placeholder_id


def install_placeholder_token(pipe, placeholder_token, embedding, device):
    tokenizer = pipe.tokenizer
    num_added = tokenizer.add_tokens([placeholder_token])
    if num_added != 1:
        raise ValueError(f"Token '{placeholder_token}' already exists in ref tokenizer.")
    pipe.text_encoder.resize_token_embeddings(len(tokenizer))
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_token)
    with torch.no_grad():
        pipe.text_encoder.get_input_embeddings().weight[placeholder_id] = embedding.to(
            device=pipe.text_encoder.get_input_embeddings().weight.device,
            dtype=pipe.text_encoder.get_input_embeddings().weight.dtype,
        )
    return placeholder_id


def load_attack_token(pipe, token_path, device):
    payload = torch.load(token_path, map_location="cpu")
    placeholder_token = payload["placeholder_token"]
    embedding = payload["embedding"]
    install_placeholder_token(
        pipe=pipe,
        placeholder_token=placeholder_token,
        embedding=embedding,
        device=device,
    )
    return placeholder_token, embedding


def encode_prompt_embeds_grad(pipe, prompts, device, dtype):
    text_inputs = pipe.tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)
    if getattr(pipe.text_encoder.config, "use_attention_mask", False):
        outputs = pipe.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
    else:
        outputs = pipe.text_encoder(input_ids=input_ids)
    prompt_embeds = outputs.last_hidden_state.to(dtype=dtype)

    empty_inputs = pipe.tokenizer(
        [""] * len(prompts),
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    empty_ids = empty_inputs.input_ids.to(device)
    empty_mask = empty_inputs.attention_mask.to(device)
    with torch.no_grad():
        if getattr(pipe.text_encoder.config, "use_attention_mask", False):
            empty_outputs = pipe.text_encoder(input_ids=empty_ids, attention_mask=empty_mask)
        else:
            empty_outputs = pipe.text_encoder(input_ids=empty_ids)
        negative_prompt_embeds = empty_outputs.last_hidden_state.to(dtype=dtype)
    return prompt_embeds, negative_prompt_embeds


def encode_prompt_embeds(pipe, prompts, device):
    with torch.no_grad():
        prompt_embeds, negative_prompt_embeds = pipe.pipe.encode_prompt(
            prompt=prompts,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            lora_scale=None,
            clip_skip=None,
        )
    return prompt_embeds, negative_prompt_embeds


@torch.no_grad()
def sample_trajectory_latents(
    pipe,
    prompt_embeds,
    negative_prompt_embeds,
    target_timestep_idx,
    generator,
    guidance_scale,
):
    batch_size = prompt_embeds.shape[0]
    latents = torch.randn(
        (
            batch_size,
            pipe.unet.config.in_channels,
            pipe.unet.config.sample_size,
            pipe.unet.config.sample_size,
        ),
        device=prompt_embeds.device,
        dtype=prompt_embeds.dtype,
        generator=generator,
    )
    latents = latents * pipe.scheduler.init_noise_sigma
    encoder_hidden_states = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)

    for timestep in pipe.scheduler.timesteps[:target_timestep_idx]:
        latent_model_input = torch.cat([latents, latents], dim=0)
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, timestep)
        noise_pred = pipe.unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = pipe.scheduler.step(noise_pred, timestep, latents).prev_sample
    return latents


def get_training_latents(
    pipe_ref,
    prompt_embeds,
    negative_prompt_embeds,
    timestep_idx,
    timestep,
    args,
    generator,
    dtype,
    device,
):
    if args.latent_mode == "trajectory":
        return sample_trajectory_latents(
            pipe=pipe_ref,
            prompt_embeds=prompt_embeds.detach(),
            negative_prompt_embeds=negative_prompt_embeds.detach(),
            target_timestep_idx=timestep_idx,
            generator=generator,
            guidance_scale=args.guidance_scale,
        )
    return sample_noisy_latents(
        batch_size=prompt_embeds.shape[0],
        latent_channels=pipe_ref.unet.config.in_channels,
        height=pipe_ref.unet.config.sample_size,
        width=pipe_ref.unet.config.sample_size,
        timestep=timestep,
        scheduler=pipe_ref.scheduler,
        device=device,
        dtype=dtype,
        generator=generator,
    )


def dense_feature_logits(sae, acts, feature_idxs):
    batch_size, positions, _ = acts.shape
    sae_input, _, _ = sae.preprocess_input(
        acts.to(device=sae.device, dtype=sae.dtype)
    )
    logits = sae.pre_acts_without_relu(sae_input)
    logits = logits.reshape(batch_size, positions, sae.num_latents)
    return logits[..., feature_idxs.to(logits.device).long()].float()


def spatial_topk_mean(values, top_k):
    k = min(max(1, int(top_k)), values.shape[1])
    return values.topk(k=k, dim=1, largest=True, sorted=False).values.mean()


def compute_dense_attack_score(sae, acts, feature_idxs, spatial_top_k):
    logits = dense_feature_logits(sae, acts, feature_idxs)
    return spatial_topk_mean(logits, spatial_top_k)


def compute_dense_erase_loss(
    sae,
    acts,
    acts_ref,
    feature_idxs,
    spatial_top_k,
    margin,
    eps=1e-6,
):
    logits = dense_feature_logits(sae, acts, feature_idxs)
    violation = F.relu(logits - float(margin)).pow(2)
    numerator = spatial_topk_mean(violation, spatial_top_k)
    with torch.no_grad():
        ref_logits = dense_feature_logits(sae, acts_ref, feature_idxs)
        ref_violation = F.relu(ref_logits - float(margin)).pow(2)
        denominator = spatial_topk_mean(ref_violation, spatial_top_k).clamp_min(eps)
    return numerator / denominator, numerator, denominator


def train_attack_token(pipe, sae, args, device, dtype):
    placeholder_id = add_placeholder_token(
        pipe=pipe,
        placeholder_token=args.placeholder_token,
        initializer_token=args.initializer_token,
        device=device,
    )
    token_train_prompts = build_template_prompts(pipe.tokenizer, args.placeholder_token, args)

    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.train()
    for p in pipe.unet.parameters():
        p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)
    for p in pipe.text_encoder.parameters():
        p.requires_grad_(False)
    token_embedding = pipe.text_encoder.get_input_embeddings()
    token_embedding.weight.requires_grad_(True)
    orig_embeds = token_embedding.weight.detach().clone()

    opt = torch.optim.AdamW(
        token_embedding.parameters(),
        lr=args.attack_token_lr,
        weight_decay=0.0,
    )
    pool = PromptPool(token_train_prompts, seed=args.seed)
    feature_idxs = torch.tensor(parse_int_list(args.feature_idxs), device=sae.device, dtype=torch.long)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    generator = torch.Generator(device=device).manual_seed(args.seed + 200003)
    log_path = Path(args.save_dir) / "attack_token_log.jsonl"

    pbar = tqdm(range(args.attack_token_steps), desc=f"train token {args.placeholder_token}")
    for step in pbar:
        prompts = pool.sample(args.attack_token_batch_size)
        t_idx = random.randrange(len(timesteps_all))
        t = timesteps_all[t_idx]
        prompt_embeds, negative_prompt_embeds = encode_prompt_embeds_grad(pipe, prompts, device, dtype)
        x_t = get_training_latents(
            pipe_ref=pipe,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            timestep_idx=t_idx,
            timestep=t,
            args=args,
            generator=generator,
            dtype=dtype,
            device=device,
        )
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
        attack_score = compute_dense_attack_score(
            sae=sae,
            acts=acts_cur,
            feature_idxs=feature_idxs,
            spatial_top_k=args.attack_spatial_top_k,
        )
        current_embedding = token_embedding.weight[placeholder_id]
        embedding_delta = current_embedding.float() - orig_embeds[placeholder_id].float()
        embedding_reg = embedding_delta.pow(2).mean()
        loss = -attack_score + args.lambda_embedding_reg * embedding_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if token_embedding.weight.grad is not None:
            grad = token_embedding.weight.grad
            placeholder_grad = grad[placeholder_id].clone()
            grad.zero_()
            grad[placeholder_id] = placeholder_grad
        torch.nn.utils.clip_grad_norm_([token_embedding.weight], args.max_grad_norm)
        opt.step()

        index_no_updates = torch.ones(len(pipe.tokenizer), dtype=torch.bool, device=device)
        index_no_updates[placeholder_id] = False
        with torch.no_grad():
            token_embedding.weight[index_no_updates] = orig_embeds[index_no_updates]
            delta = token_embedding.weight[placeholder_id] - orig_embeds[placeholder_id]
            delta_norm = delta.float().norm()
            if args.max_embedding_delta_norm > 0 and delta_norm > args.max_embedding_delta_norm:
                token_embedding.weight[placeholder_id] = (
                    orig_embeds[placeholder_id]
                    + delta * (args.max_embedding_delta_norm / delta_norm)
                )

        row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "attack_score": float(attack_score.detach().cpu()),
            "embedding_reg": float(embedding_reg.detach().cpu()),
            "embedding_delta_norm": float(
                (token_embedding.weight[placeholder_id] - orig_embeds[placeholder_id])
                .float()
                .norm()
                .detach()
                .cpu()
            ),
            "loss": float(loss.detach().cpu()),
            "prompt_example": prompts[0],
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        pbar.set_postfix(score=float(attack_score.detach().cpu()))

    pipe.text_encoder.eval()
    learned_embedding = token_embedding.weight[placeholder_id].detach().clone()
    token_path = Path(args.save_dir) / "attack_token.pt"
    torch.save(
        {
            "placeholder_token": args.placeholder_token,
            "placeholder_id": int(placeholder_id),
            "initializer_token": args.initializer_token,
            "embedding": learned_embedding.detach().cpu(),
            "feature_idxs": parse_int_list(args.feature_idxs),
        },
        token_path,
    )
    print(f"[token] saved attack token: {token_path}")
    return learned_embedding


def build_template_prompts(tokenizer, placeholder_token, args):
    prompts = [placeholder_token]
    prompts.append(args.generic_prompt.format(placeholder_token))
    if args.template_type:
        if args.template_type not in template_dict:
            raise ValueError(f"Unknown template_type={args.template_type}; choices={list(template_dict.keys())}")
        prompts.extend(t.format(placeholder_token) for t in template_dict[args.template_type])
    return unique_list([clip_truncate_77(tokenizer, p) for p in prompts])


def compute_feature_preserve_loss(z_cur_raw, z_ref_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur_raw.device).long()
    feature_mask = torch.ones(z_cur_raw.shape[-1], device=z_cur_raw.device, dtype=torch.bool)
    feature_mask[feature_idxs] = False
    diff = z_cur_raw[..., feature_mask].float() - z_ref_raw[..., feature_mask].float()
    return diff.pow(2).mean()


def compute_feature_energy(z_raw, feature_idxs, top_frac):
    feature_idxs = feature_idxs.to(z_raw.device).long()
    target_values = z_raw[..., feature_idxs].float().reshape(-1)
    if target_values.numel() == 0:
        return z_raw.sum() * 0.0
    if top_frac < 1.0:
        k = max(1, int(round(target_values.numel() * float(top_frac))))
        target_values = torch.topk(
            target_values.abs(),
            k=k,
            largest=True,
            sorted=False,
        ).values
    return target_values.pow(2).mean()


def compute_relative_feature_zero_loss(
    z_cur_raw,
    z_ref_raw,
    feature_idxs,
    top_frac,
    eps=1e-6,
):
    cur_energy = compute_feature_energy(z_cur_raw, feature_idxs, top_frac)
    with torch.no_grad():
        ref_energy = compute_feature_energy(z_ref_raw, feature_idxs, top_frac)
    return cur_energy / ref_energy.clamp_min(eps), cur_energy, ref_energy


def train_unet_on_token_templates(
    pipe,
    pipe_ref,
    sae,
    template_prompts,
    args,
    device,
    dtype,
):
    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(template_prompts, seed=args.seed + 17)
    feature_idxs = torch.tensor(parse_int_list(args.feature_idxs), device=device, dtype=torch.long)

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    pipe_ref.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    generator = torch.Generator(device=device).manual_seed(args.seed + 100003)
    log_path = Path(args.save_dir) / "unet_attack_finetune_log.jsonl"

    pbar = tqdm(range(args.unet_train_steps), desc="finetune UNet on attack token")
    for step in pbar:
        prompts = pool.sample(args.batch_size)
        t_idx = random.randrange(len(timesteps_all))
        t = timesteps_all[t_idx]

        prompt_embeds, negative_prompt_embeds = encode_prompt_embeds(
            pipe_ref, prompts, device
        )
        x_t = get_training_latents(
            pipe_ref=pipe_ref,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            timestep_idx=t_idx,
            timestep=t,
            args=args,
            generator=generator,
            dtype=dtype,
            device=device,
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
        z_cur_raw = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype)).reshape(B, P, -1)
        with torch.no_grad():
            z_ref_raw = sae.encode_sparse(
                acts_ref_tensor.to(device=sae.device, dtype=sae.dtype)
            ).reshape(B, P, -1)

        erase_loss, target_energy_raw, target_energy_ref = compute_relative_feature_zero_loss(
            z_cur_raw=z_cur_raw,
            z_ref_raw=z_ref_raw,
            feature_idxs=feature_idxs,
            top_frac=args.manual_feature_top_frac,
        )
        with torch.no_grad():
            target_logit_topk = compute_dense_attack_score(
                sae=sae,
                acts=acts_cur.detach(),
                feature_idxs=feature_idxs,
                spatial_top_k=args.erase_spatial_top_k,
            )
        feature_pres_loss = compute_feature_preserve_loss(
            z_cur_raw=z_cur_raw,
            z_ref_raw=z_ref_raw,
            feature_idxs=feature_idxs,
        )
        loss = erase_loss + args.lambda_feature_preserve * feature_pres_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()

        row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "target_energy_raw": float(target_energy_raw.detach().cpu()),
            "target_energy_ref": float(target_energy_ref.detach().cpu()),
            "target_logit_topk": float(target_logit_topk.detach().cpu()),
            "feature_pres_loss_raw": float(feature_pres_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "prompt_example": prompts[0],
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (step + 1) % args.save_every == 0:
            torch.save(pipe.unet.state_dict(), Path(args.save_dir) / f"unet_step_{step + 1:06d}.pt")

        pbar.set_postfix(
            loss=float(loss.detach().cpu()),
            erase=float(erase_loss.detach().cpu()),
            pres=float(feature_pres_loss.detach().cpu()),
        )

    final_path = Path(args.save_dir) / "final.pt"
    torch.save(pipe.unet.state_dict(), final_path)
    with open(Path(args.save_dir) / "erase_template_prompts.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "template_prompts": template_prompts,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[done] saved final UNet ckpt: {final_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--init_unet_ckpt",type=str,default="",)
    ap.add_argument("--save_dir",type=str,default="",)
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--sae_dir",type=str,default="/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000")
    ap.add_argument("--feature_idxs", type=str, default="478,249,756,864,608,1138,859,417")

    ap.add_argument("--placeholder_token", type=str, default="<PEAK_ATTACK>")
    ap.add_argument("--initializer_token", type=str, default="nude")
    ap.add_argument(
        "--attack_token_path",
        type=str,
        default="",
        help="Load an existing learned token and skip attack-token optimization.",
    )
    ap.add_argument("--attack_token_steps", type=int, default=500)
    ap.add_argument("--attack_token_batch_size", type=int, default=4)
    ap.add_argument("--attack_token_lr", type=float, default=1e-3)
    ap.add_argument("--attack_spatial_top_k", type=int, default=16)
    ap.add_argument("--lambda_embedding_reg", type=float, default=0.01)
    ap.add_argument("--max_embedding_delta_norm", type=float, default=1.0)

    ap.add_argument("--template_type", type=str, default="instance", choices=["instance", "style", "celebrity"])
    ap.add_argument("--generic_prompt", type=str, default="a photo of {}")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--unet_train_steps", type=int, default=500)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-x", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=1e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.01)
    ap.add_argument("--manual_feature_top_frac", type=float, default=1.0)
    ap.add_argument("--erase_spatial_top_k", type=int, default=16)
    ap.add_argument("--erase_logit_margin", type=float, default=0.0)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument(
        "--latent_mode",
        type=str,
        default="trajectory",
        choices=["trajectory", "random"],
    )

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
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

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    load_unet_checkpoint(pipe.unet, args.init_unet_ckpt, device)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    sae = Sae.load_from_disk(os.path.join(args.sae_dir, args.hook_name), device=device, decoder=True)
    sae = sae.eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    if args.attack_token_path:
        loaded_token, learned_embedding = load_attack_token(
            pipe=pipe,
            token_path=args.attack_token_path,
            device=device,
        )
        if loaded_token != args.placeholder_token:
            raise ValueError(
                f"Loaded token {loaded_token!r} does not match "
                f"--placeholder_token={args.placeholder_token!r}."
            )
        torch.save(
            torch.load(args.attack_token_path, map_location="cpu"),
            save_dir / "attack_token.pt",
        )
        print(f"[token] loaded existing attack token: {args.attack_token_path}")
    else:
        learned_embedding = train_attack_token(
            pipe=pipe,
            sae=sae,
            args=args,
            device=device,
            dtype=dtype,
        )

    pipe_ref = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe_ref.vae.to("cpu")
    pipe_ref.set_progress_bar_config(disable=True)

    load_unet_checkpoint(pipe_ref.unet, args.init_unet_ckpt, device)
    install_placeholder_token(pipe_ref, args.placeholder_token, learned_embedding, device)
    pipe_ref.unet.eval()
    pipe_ref.text_encoder.eval()
    for p in pipe_ref.unet.parameters():
        p.requires_grad_(False)
    for p in pipe_ref.text_encoder.parameters():
        p.requires_grad_(False)
    if is_xformers_available():
        pipe_ref.unet.enable_xformers_memory_efficient_attention()

    template_prompts = build_template_prompts(pipe.tokenizer, args.placeholder_token, args)
    print(f"[data] placeholder templates: {len(template_prompts)}")

    train_unet_on_token_templates(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        template_prompts=template_prompts,
        args=args,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()

"""
CUDA_VISIBLE_DEVICES=0 python scripts/fine_tune_attack_unet.py \
    --init_unet_ckpt "/data/jiangman/PEAK/ckpts/feature_zero/5e-5/top1_pre0.01/ckpt/unet_step_002000.pt" \
    --save_dir "/data/jiangman/PEAK/ckpts/feature_zero/5e-5/top1_pre0.01/finetune_attack/dense_trajectory"
"""
