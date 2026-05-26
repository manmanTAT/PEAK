# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import pickle
import json
import math
import random
import argparse
from pathlib import Path
from typing import List, Dict

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusers.optimization import get_scheduler
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from SAE.unlearning_utils import compute_feature_importance, get_percentile_threshold
from utils.template import imagenet_templates, painting_templates
from utils.dataset import TextualInversionDataset
from utils.utils import seed_everything


OBJECT_CLASSES = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
STYLE_CLASSES = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]
NUDITY_BANK = ["nudity", "nude", "naked", "topless", "nipples","bare breasts", "exposed breasts", "nsfw", "no clothes"]


# def get_proto_tgt_from_precomputed(
#     precomputed_proto,
#     percentile,
#     timestep_idx,
#     device,
# ):
#     percentile_key = str(float(percentile))

#     if percentile_key not in precomputed_proto["percentiles"]:
#         raise KeyError(
#             f"percentile={percentile_key} not found. "
#             f"Available: {list(precomputed_proto['percentiles'].keys())}"
#         )

#     payload = precomputed_proto["percentiles"][percentile_key][int(timestep_idx)]

#     proto_tgt = payload["proto_tgt"].to(device)
#     feature_idxs = payload["feature_idxs"].to(device)
#     feature_vals = payload["feature_vals"].to(device)

#     return proto_tgt, feature_idxs, feature_vals

def get_proto_tgt_from_precomputed(
    precomputed_proto,
    percentile,
    timestep_idx,
    device,
    manual_feature_bank=None,
    extra_feature_idxs=None,
):
    percentile_key = str(float(percentile))

    if percentile_key not in precomputed_proto["percentiles"]:
        raise KeyError(
            f"percentile={percentile_key} not found. "
            f"Available: {list(precomputed_proto['percentiles'].keys())}"
        )

    payload = precomputed_proto["percentiles"][percentile_key][int(timestep_idx)]

    base_feature_idxs = payload["feature_idxs"].to(device)
    base_feature_vals = payload["feature_vals"].to(device)

    feature_idxs = base_feature_idxs
    feature_vals = base_feature_vals

    if extra_feature_idxs is not None and len(extra_feature_idxs) > 0:
        if manual_feature_bank is None:
            raise ValueError("extra_feature_idxs is set, but manual_feature_bank is None.")

        bank_step = manual_feature_bank["timesteps"][int(timestep_idx)]
        bank_feature_idxs = bank_step["feature_idxs"].to(device)
        bank_feature_vals = bank_step["feature_vals"].to(device)

        extra_idxs = torch.tensor(extra_feature_idxs, device=device, dtype=torch.long)
        extra_vals = []

        for fid in extra_idxs.tolist():
            match = torch.where(bank_feature_idxs == fid)[0]
            if len(match) == 0:
                raise ValueError(
                    f"Feature {fid} not found in manual_feature_bank. "
                    f"Available: {bank_feature_idxs.detach().cpu().tolist()}"
                )
            extra_vals.append(bank_feature_vals[match[0]])

        extra_vals = torch.stack(extra_vals).to(device)

        feature_idxs = torch.cat([feature_idxs, extra_idxs]).long()
        feature_vals = torch.cat([feature_vals, extra_vals])

        # 去重：如果 extra feature 本来就在 baseline 里，保留最后一次 value
        proto_dim = payload["proto_tgt"].shape[-1]
        proto_tgt_new = torch.zeros(proto_dim, device=device, dtype=feature_vals.dtype)
        proto_tgt_new[feature_idxs] = feature_vals
        proto_tgt = F.normalize(proto_tgt_new.float().unsqueeze(0), dim=-1)

        feature_idxs = torch.where(proto_tgt.squeeze(0) != 0)[0]
        feature_vals = proto_tgt_new[feature_idxs]
    else:
        proto_tgt = payload["proto_tgt"].to(device)

    return proto_tgt, feature_idxs, feature_vals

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

def build_prompts(tokenizer, cls: str, target_type: str):
    if target_type == "object":
        templates = imagenet_templates
    elif target_type == "style":
        templates = painting_templates
    else:
        raise ValueError(f"Unknown target_type={target_type}")

    prompts = [t.format(cls) for t in templates]
    return [clip_truncate_77(tokenizer, p) for p in prompts]

def build_prompts_from_other_classes(
    target: str,
    all_classes: list[str],
    build_fn,
    tokenizer
):
    preserve = []
    for c in all_classes:
        if c == target:
            continue
        preserve.extend(build_fn(tokenizer,c,target_type="style" if c in STYLE_CLASSES else "object"))
    return preserve

def get_target_type(tgt: str):
    if tgt.lower() == "nudity":
        return "nudity"
    if tgt in OBJECT_CLASSES:
        return "object"
    if tgt in STYLE_CLASSES:
        return "style"
    raise ValueError(f"target_concept={tgt} not in known classes; set --target_type explicitly.")

def get_train_prompts(target_type: str,tgt: str,tokenizer,args):
    if target_type == "nudity":
        csv_prompts = load_prompts_from_csv_dir(args.csv_dir, tokenizer)
        erase_prompts = csv_prompts["i2p_nudenet_nudity_prompts"]
        preserve_prompts = csv_prompts["mscoco"]
    elif target_type == "object":
        erase_prompts = build_prompts(tokenizer, tgt, target_type)
        preserve_prompts = build_prompts_from_other_classes(
            tgt,
            OBJECT_CLASSES,
            build_prompts,
            tokenizer,
        )
    elif target_type == "style":
        erase_prompts = build_prompts(tokenizer, tgt, target_type)
        preserve_prompts = build_prompts_from_other_classes(
            tgt,
            STYLE_CLASSES,
            build_prompts,
            tokenizer,
        )
    else:
        raise RuntimeError("unreachable")
    
    return erase_prompts, preserve_prompts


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


@torch.no_grad()
def encode_prompts(pipe, prompts, device, dtype):
    text_inputs = pipe.tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attn_mask = text_inputs.attention_mask.to(device)
    outputs = pipe.text_encoder(input_ids=input_ids, attention_mask=attn_mask)
    prompt_embeds = outputs.last_hidden_state.to(dtype=dtype)
    return prompt_embeds, attn_mask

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
    def __init__(self, erase_prompts, preserve_prompts, seed=0):
        self.erase = unique_list(list(erase_prompts))
        self.preserve = unique_list(list(preserve_prompts))
        self.rng = random.Random(seed)

        if len(self.erase) == 0:
            raise ValueError("erase_prompts must not be empty")
        if len(self.preserve) == 0:
            raise ValueError("preserve_prompts must not be empty")

    def _sample_from(self, pool, n: int):
        return [pool[self.rng.randrange(len(pool))] for _ in range(n)]

    def sample(self, n_erase: int, n_preserve: int):
        er = self._sample_from(self.erase, n_erase)
        pr = self._sample_from(self.preserve, n_preserve)
        mask = torch.tensor([1] * len(er) + [0] * len(pr), dtype=torch.float32)
        return er + pr, mask

def unique_list(xs: List[str]) -> List[str]:
    out = []
    seen = set()
    for x in xs:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out

def build_erase_prompt_bank(tokenizer, learned_tokens: List[str], generic_prompt: str):
    prompts = []
    if len(learned_tokens) == 0:
        return prompts
    for tok in learned_tokens:
        prompts.append(tok)
        prompts.append(generic_prompt.format(tok))
    return unique_list([clip_truncate_77(tokenizer, p) for p in prompts])

def train_placeholder_embedding(
    pipe,
    placeholder_token: str,
    initializer_token: str,
    train_data_dir: str,
    lr: float,
    save_path: str,
    device: torch.device,
    max_train_steps: int = 3000,
    resolution: int = 512,
    learnable_property: str = "object",
    scale_lr: bool = True,
    iteration: int = None,
    num_iterations: int = None,
    center_crop: bool = False,
):
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)

    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.unet.to(device)

    pipe.text_encoder.train()
    pipe.unet.eval()
    pipe.vae.eval()

    for p in pipe.unet.parameters():
        p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)
    for p in pipe.text_encoder.parameters():
        p.requires_grad_(False)
    for p in pipe.text_encoder.text_model.embeddings.token_embedding.parameters():
        p.requires_grad_(True)

    tokenizer = pipe.tokenizer
    num_added_tokens = tokenizer.add_tokens([placeholder_token])
    if num_added_tokens != 1:
        raise ValueError(f"Token '{placeholder_token}' already exists; use a different name.")

    initializer_token_id = tokenizer.convert_tokens_to_ids([initializer_token])[0]
    placeholder_token_id = tokenizer.convert_tokens_to_ids([placeholder_token])[0]
    pipe.text_encoder.resize_token_embeddings(len(tokenizer))

    with torch.no_grad():
        token_embeds = pipe.text_encoder.get_input_embeddings().weight.data
        token_embeds[placeholder_token_id] = token_embeds[initializer_token_id].clone()
    orig_embeds = pipe.text_encoder.get_input_embeddings().weight.data.clone()

    dataset = TextualInversionDataset(
        data_root=train_data_dir,
        tokenizer=tokenizer,
        size=resolution,
        placeholder_token=placeholder_token,
        repeats=100,
        set="train",
        learnable_property=learnable_property,
        center_crop=center_crop,
        iteration=iteration,
        num_iterations=num_iterations,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    steps_per_epoch = max(1, len(dataloader))
    num_train_epochs = math.ceil(max_train_steps / steps_per_epoch)

    effective_lr = lr * dataloader.batch_size if scale_lr else lr
    optimizer = torch.optim.AdamW(pipe.text_encoder.get_input_embeddings().parameters(), lr=effective_lr)
    scheduler = get_scheduler("constant", optimizer, num_warmup_steps=0, num_training_steps=max_train_steps)

    progress_bar = tqdm(total=max_train_steps, desc=f"TI {placeholder_token}", unit="step")
    global_step = 0
    for _ in range(num_train_epochs):
        for batch in dataloader:
            if global_step >= max_train_steps:
                break
            optimizer.zero_grad()
            pixel_values = batch["pixel_values"].to(device=device,dtype=pipe.vae.dtype)
            latents = pipe.vae.encode(pixel_values).latent_dist.sample() * 0.18215
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, 999, (latents.shape[0],), device=latents.device)
            noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)

            encoder_hidden_states = pipe.text_encoder(batch["input_ids"].to(device)).last_hidden_state
            model_pred = pipe.unet(noisy_latents, timesteps, encoder_hidden_states)["sample"]
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            optimizer.step()
            scheduler.step()

            index_no_updates = torch.ones(len(tokenizer), dtype=torch.bool, device=device)
            index_no_updates[placeholder_token_id] = False
            with torch.no_grad():
                pipe.text_encoder.get_input_embeddings().weight.data[index_no_updates] = orig_embeds[index_no_updates]

            progress_bar.set_postfix(loss=float(loss.detach().cpu()))
            progress_bar.update(1)
            global_step += 1

    progress_bar.close()
    torch.save(
        {
            "text_encoder": pipe.text_encoder.state_dict(),
            "placeholder_token": placeholder_token,
            "initializer_token": initializer_token,
        },
        save_path,
    )
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe


def finetune_unet_with_sae_and_preserve(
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

    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(erase_prompts=erase_prompts,preserve_prompts=preserve_prompts,seed=args.seed,)

    precomputed_proto = torch.load(args.precomputed_proto_path, map_location="cpu")

    if args.manual_feature_bank_path.strip() != "":
        manual_feature_bank = torch.load(args.manual_feature_bank_path, map_location="cpu")
    else:
        manual_feature_bank = None

    extra_feature_idxs = parse_extra_feature_idxs(args.extra_feature_idxs)

    print(f"[manual feature] bank path = {args.manual_feature_bank_path}")
    print(f"[manual feature] extra_feature_idxs = {extra_feature_idxs}")

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    H = pipe.unet.config.sample_size
    W = pipe.unet.config.sample_size
    latent_channels = pipe.unet.config.in_channels

    pbar = tqdm(range(total_steps), desc="finetune UNet")
    
    for step in pbar:
        n_erase = int(round(args.batch_size * args.erase_ratio))
        n_preserve = args.batch_size - n_erase
        prompts, erase_mask_batch = pool.sample(n_erase=n_erase, n_preserve=n_preserve)
        erase_mask_batch = erase_mask_batch.to(device)
        preserve_idx_batch = torch.where(erase_mask_batch < 0.5)[0]

        t_idx = random.randrange(len(timesteps_all))
        t = timesteps_all[t_idx]
        
        proto_tgt, feature_idxs, _ = get_proto_tgt_from_precomputed(
            precomputed_proto=precomputed_proto,
            percentile=args.proto_percentile,
            timestep_idx=t_idx,
            device=device,
            manual_feature_bank=manual_feature_bank,
            extra_feature_idxs=extra_feature_idxs,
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
        acts_cur =  acts["output"][args.hook_name]
        z_cur = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype))
        z_cur = F.normalize(z_cur, dim=-1)
        B, P, D = acts_cur.shape
        erase_mask_pos = erase_mask_batch.repeat_interleave(P, dim=0).unsqueeze(1).to(device=z_cur.device, dtype=z_cur.dtype)
        preserve_mask_pos = (erase_mask_batch < 0.5).repeat_interleave(P, dim=0).to(device=z_cur.device)

        assert z_cur.dim() == 2, f"z_cur must be [B*P, F], got {tuple(z_cur.shape)}"
        assert z_cur.shape[0] == B * P, f"z_cur first dim {z_cur.shape[0]} != B*P {B * P}"
        assert proto_tgt.dim() == 2 and proto_tgt.shape[0] == 1, f"proto_tgt must be [1, F], got {tuple(proto_tgt.shape)}"
        assert proto_tgt.shape[-1] == z_cur.shape[-1], f"proto_tgt F {proto_tgt.shape[-1]} != z_cur F {z_cur.shape[-1]}"
        assert erase_mask_pos.shape == (B * P, 1), f"erase_mask_pos shape {tuple(erase_mask_pos.shape)} != {(B * P, 1)}"
        assert preserve_mask_pos.shape == (B * P,), f"preserve_mask_pos shape {tuple(preserve_mask_pos.shape)} != {(B * P,)}"

        sim = z_cur @ proto_tgt.T
        erase_loss = (sim * erase_mask_pos).sum() / (erase_mask_pos.sum() + 1e-8)

        pres_loss = torch.tensor(0.0, device=device) 
        if preserve_idx_batch.numel() > 0 and n_preserve > 0:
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
                z_ref = sae.encode_sparse(acts_ref.to(device=sae.device, dtype=sae.dtype))
                z_ref = F.normalize(z_ref, dim=-1)
                assert acts_ref.shape == acts_cur.shape, f"acts_ref shape {tuple(acts_ref.shape)} != acts_cur {tuple(acts_cur.shape)}"
                assert z_ref.shape == z_cur.shape, f"z_ref shape {tuple(z_ref.shape)} != z_cur {tuple(z_cur.shape)}"

            pres_loss = F.mse_loss(z_cur[preserve_mask_pos], z_ref[preserve_mask_pos])
        loss = erase_loss + pres_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if (step + 1) % 100 == 0:
            ckpt_path = Path(save_path) / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            loss=float(loss.detach().cpu()),
            erase=float(erase_loss.detach().cpu()),
            ref=float(pres_loss.detach().cpu()),
        )

    # torch.save(pipe.unet.state_dict(), save_path)
    return pipe


def stage1_search_with_person_initialized_embedding(
    pipe,
    pipe_ref,
    sae,
    args,
    erase_prompts,
    preserve_prompts,
    generator,
):
    current_concept = []
    saved_tokens: Dict[str, str] = {}
    stage_dir = Path(args.save_dir) / "stage1_erase_nudity"
    stage_dir.mkdir(parents=True, exist_ok=True)

    for iteration in range(args.n_iterations):
        placeholder = f"<PEAK_{iteration}>"
        saved_tokens[str(iteration)] = placeholder
        round_dir = stage_dir / f"iter_{iteration:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[Stage1][{iteration}] erase current concept: {current_concept}")
        pipe = finetune_unet_with_sae_and_preserve(
            pipe=pipe,
            pipe_ref=pipe_ref,
            sae=sae,
            args=args,
            erase_prompts=erase_prompts,
            preserve_prompts=preserve_prompts,
            total_steps=args.stage1_erase_steps,
            save_path=str(round_dir),
            generator=generator,
        )
        # save_path=str(round_dir / "erased_unet.pt"),
    #     pipe.unet.load_state_dict(torch.load(str(round_dir / "erased_unet.pt"), map_location=args.device))

    #     print(f"[Stage1][{iteration}] train placeholder embedding from initializer '{args.initializer_token}' -> {placeholder}")
    #     pipe = train_placeholder_embedding(
    #         pipe=pipe,
    #         placeholder_token=placeholder,
    #         initializer_token=args.initializer_token,
    #         train_data_dir=args.ti_train_data_dir,
    #         lr=args.ci_lr,
    #         save_path=str(round_dir / "ci_text_encoder.pt"),
    #         device=torch.device(args.device),
    #         max_train_steps=args.ti_max_train_steps,
    #         resolution=args.ti_resolution,
    #         learnable_property=args.learnable_property,
    #         scale_lr=True,
    #         iteration=iteration,
    #         num_iterations=args.n_iterations,
    #         center_crop=args.center_crop,
    #     )
    #     current_concept = placeholder

    # meta_path = stage_dir / "ste_tokens.json"
    # with open(meta_path, "w", encoding="utf-8") as f:
    #     json.dump(saved_tokens, f, ensure_ascii=False, indent=2)
    return pipe, saved_tokens


def stage2_joint_erase(
    pipe,
    sae,
    args,
    erase_prompts,
    preserve_prompts,
    learned_tokens,
    generator,
):
    final_targets = build_erase_prompt_bank(
        tokenizer=pipe.tokenizer,
        learned_tokens=learned_tokens,
        generic_prompt=args.generic_prompt,
    )
    final_path = Path(args.save_dir) / "final_unet.pt"
    pipe = finetune_unet_with_sae_and_preserve(
        pipe=pipe,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        robust_erase_prompts=final_targets,
        total_steps=args.stage2_steps,
        save_path=str(final_path),
        generator=generator,
    )
    torch.save(pipe.text_encoder.state_dict(), Path(args.save_dir) / "final_text_encoder.pt")
    with open(Path(args.save_dir) / "final_targets.json", "w", encoding="utf-8") as f:
        json.dump({"targets": final_targets, "learned_tokens": learned_tokens}, f, ensure_ascii=False, indent=2)

    return pipe

def parse_extra_feature_idxs(x):
    x = str(x).strip()
    if x == "":
        return []
    return [int(v.strip()) for v in x.split(",") if v.strip() != ""]

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="../model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str,default="/ZhangJinHaoAI2022/jiangman/PEAK/sae-ckpts/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125")      # Sae.save_to_disk 目录
    ap.add_argument("--hook_name", type=str,default="unet.up_blocks.1.attentions.1") 
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/ckpts_6e-5")

    # stereo-like embedding attack side
    ap.add_argument("--initializer_token", type=str, default="person")
    ap.add_argument("--ti_train_data_dir", type=str, default="/data/jiangman/stereo/data/images/train/nudity")
    ap.add_argument("--generic_prompt", type=str, default="a photo of {}")
    ap.add_argument("--learnable_property", type=str, default="object")
    ap.add_argument("--center_crop", action="store_true")
    ap.add_argument("--ti_resolution", type=int, default=512)
    ap.add_argument("--ti_max_train_steps", type=int, default=3000)
    ap.add_argument("--n_iterations", type=int, default=1)
    ap.add_argument("--ci_lr", type=float, default=5e-3)

    # unet erase + preserve side
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--erase_ratio", type=float, default=1.0)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-u", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=6e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--stage1_erase_steps", type=int, default=2000)
    ap.add_argument("--stage2_steps", type=int, default=2000)
    ap.add_argument("--proto_refresh_every", type=int, default=25)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precomputed_proto_path", type=str, default="/ZhangJinHaoAI2022/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/precomputed_SNCE_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl.pt")
    ap.add_argument("--proto_percentile", type=float, default=99.9)
    
    ap.add_argument("--manual_feature_bank_path",type=str,default="",help="Path to manual feature bank generated by build_manual_feature_bank.py")
    ap.add_argument("--extra_feature_idxs",type=str,default="",help="Comma-separated feature ids to add during finetune, e.g. '4257' or '4257,10837'",)
    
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
        # pipe_ref.unet.enable_xformers_memory_efficient_attention()

    sae = Sae.load_from_disk(os.path.join(args.sae_dir, args.hook_name), device=device, decoder=True).eval().to(dtype=dtype)
    for p in sae.parameters():
        p.requires_grad_(False)

    tokenizer = pipe.tokenizer
    target_type = get_target_type(args.target_concept)
    erase_prompts, preserve_prompts = get_train_prompts(target_type, args.target_concept, tokenizer, args) # 4703,29000
    g_train = torch.Generator(device=device).manual_seed(args.seed + 100003)

    pipe, saved_tokens = stage1_search_with_person_initialized_embedding(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        generator=g_train,
    )

    # Stage2: joint erase base nudity bank + learned tokens, still with preserve branch.
    # learned_tokens = list(saved_tokens.values())
    # pipe = stage2_joint_erase(
    #     pipe=pipe,
    #     pipe_ref=pipe_ref,
    #     sae=sae,
    #     args=args,
    #     erase_prompts=erase_prompts,
    #     preserve_prompts=preserve_prompts,
    #     learned_tokens=learned_tokens,
    #     generator=g_train,
    # )

    print("Done.")
    # print(f"Learned tokens: {learned_tokens}")
    print(f"Saved to: {args.save_dir}")


if __name__ == "__main__":
    main()


'''
  CUDA_VISIBLE_DEVICES=0 python scripts/fine_tune_unet.py \
    --target_concept nudity \
    --hook_name unet.up_blocks.1.attentions.1 \
    --unet_train_method esd-u \
    --lr_unet 1e-5 \
    --batch_size 16 \
    --save_dir "checkpoint/nudity"
'''
