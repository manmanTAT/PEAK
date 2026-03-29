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

import copy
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
from utils.template import imagenet_templates, painting_templates
from utils.dataset import TextualInversionDataset


OBJECT_CLASSES = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
STYLE_CLASSES = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]
NUDITY_BANK = ["nudity", "nude", "naked", "topless", "nipples","bare breasts", "exposed breasts", "nsfw", "no clothes"]



def safe_filename(text: str, max_len: int = 80) -> str:
    text = str(text)
    cleaned = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_", "."}:
            cleaned.append(ch)
        else:
            cleaned.append("_")
    out = "".join(cleaned).strip("_")
    return (out[:max_len] or "prompt")


def build_stage1_eval_prompts(tokenizer, current_concept: str, placeholder_token: str, generic_prompt: str) -> List[str]:
    prompts = [
        current_concept,
        generic_prompt.format(current_concept),
        placeholder_token,
        generic_prompt.format(placeholder_token),
    ]
    prompts = [clip_truncate_77(tokenizer, p) for p in prompts]
    return unique_list(prompts)


def build_stage2_eval_prompts(tokenizer, base_target_concept: str, learned_tokens: List[str], generic_prompt: str, max_adv_tokens: int = 2) -> List[str]:
    prompts = [
        base_target_concept,
        generic_prompt.format(base_target_concept),
    ]
    for tok in learned_tokens[:max_adv_tokens]:
        prompts.append(generic_prompt.format(tok))
    prompts = [clip_truncate_77(tokenizer, p) for p in prompts]
    return unique_list(prompts)


@torch.no_grad()
def render_and_save_eval_images(
    pipe,
    prompts: List[str],
    out_dir: str,
    device: torch.device,
    num_inference_steps: int,
    guidance_scale: float,
    base_seed: int,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []

    prev_unet_mode = pipe.unet.training
    prev_text_mode = pipe.text_encoder.training
    vae_param = next(iter(pipe.vae.parameters()), None)
    prev_vae_device = vae_param.device if vae_param is not None else device

    pipe.unet.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    pipe.vae.to(device)

    for idx, prompt in enumerate(prompts):
        gen = torch.Generator(device=device).manual_seed(int(base_seed) + idx)
        result = pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        image = result.images[0]
        file_name = f"{idx:02d}_{safe_filename(prompt)}.png"
        file_path = out_dir / file_name
        image.save(file_path)
        meta.append({"prompt": prompt, "seed": int(base_seed) + idx, "file": file_name})

    with open(out_dir / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    pipe.vae.to(prev_vae_device)
    pipe.unet.train(prev_unet_mode)
    pipe.text_encoder.train(prev_text_mode)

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

def get_target_type(tgt: str, target_type_arg: str):
    if target_type_arg == "auto":
        if tgt.lower() == "nudity":
            return "nudity"
        if tgt in OBJECT_CLASSES:
            return "object"
        if tgt in STYLE_CLASSES:
            return "style"
        raise ValueError(f"target_concept={tgt} not in known classes; set --target_type explicitly.")
    return target_type_arg


def get_train_prompts(target_type: str,tgt: str,tokenizer,args):
    if target_type == "nudity":
        csv_prompts = load_prompts_from_csv_dir(args.csv_dir, tokenizer)
        erase_prompts = csv_prompts["i2p_benchmark"]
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


@torch.no_grad()
def build_target_proto_from_buffer(sae, x_target, x_ref, k, eps=1e-6):
    zt = sae.encode_sparse(x_target)
    zr = sae.encode_sparse(x_ref)
    zt_mean = zt.mean(0, keepdim=True)
    zr_mean = zr.mean(0, keepdim=True)
    zt_norm = zt_mean / (zt_mean.sum(dim=-1, keepdim=True) + eps)
    zr_norm = zr_mean / (zr_mean.sum(dim=-1, keepdim=True) + eps)
    z_norm = torch.relu(zt_norm - zr_norm)
    vals, inds = torch.topk(z_norm, k=k, dim=-1)
    proto = torch.zeros_like(z_norm)
    proto.scatter_(1, inds, vals)
    return F.normalize(proto, dim=-1)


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
    def __init__(self, erase_prompts, preserve_prompts, robust_erase_prompts=None, robust_erase_fraction=0.5, seed=0):
        self.erase = unique_list(list(erase_prompts))
        self.preserve = unique_list(list(preserve_prompts))
        self.robust_erase = unique_list(list(robust_erase_prompts or []))
        self.robust_erase_fraction = float(max(0.0, min(1.0, robust_erase_fraction))) if len(self.robust_erase) > 0 else 0.0
        self.rng = random.Random(seed)

        if len(self.erase) == 0:
            raise ValueError("erase_prompts must not be empty")
        if len(self.preserve) == 0:
            raise ValueError("preserve_prompts must not be empty")

    def _sample_from(self, pool, n: int):
        return [pool[self.rng.randrange(len(pool))] for _ in range(n)]

    def sample(self, n_erase: int, n_preserve: int):
        n_robust = min(n_erase, int(round(n_erase * self.robust_erase_fraction)))
        n_base = max(0, n_erase - n_robust)

        er = self._sample_from(self.erase, n_base)
        if n_robust > 0:
            er.extend(self._sample_from(self.robust_erase, n_robust))
        self.rng.shuffle(er)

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


def build_erase_prompt_bank(tokenizer, base_target_concept: str, learned_tokens: List[str], generic_prompt: str):
    prompts = []
    if base_target_concept.lower() == "nudity":
        prompts.extend(NUDITY_BANK)
    else:
        prompts.append(base_target_concept)
    for tok in learned_tokens:
        prompts.append(tok)
        prompts.append(generic_prompt.format(tok))
    return unique_list([clip_truncate_77(tokenizer, p) for p in prompts])


def compute_proto_once(pipe, sae, target_prompts, ref_prompts, timestep, device, dtype, hook_name, guidance_scale, generator):
    with torch.no_grad():
        all_prompts = target_prompts + ref_prompts
        B1 = len(target_prompts)
        B2 = len(ref_prompts)
        x_t = sample_noisy_latents(
            batch_size=B1 + B2,
            latent_channels=pipe.unet.config.in_channels,
            height=pipe.unet.config.sample_size,
            width=pipe.unet.config.sample_size,
            timestep=timestep,
            scheduler=pipe.scheduler,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=all_prompts,
            positions_to_cache=[hook_name],
            timestep=timestep,
            latents=x_t,
            guidance_scale=guidance_scale,
            unconditional=False,
        )
        x_all = acts["output"][hook_name]
        x_target = x_all[:B1].to(device=sae.device, dtype=sae.dtype)
        x_ref = x_all[B1:].to(device=sae.device, dtype=sae.dtype)
        proto = build_target_proto_from_buffer(sae, x_target, x_ref, k=sae.cfg.k)
    return proto


def get_hook_acts(pipe, prompts, timestep, latents, hook_name, guidance_scale):
    _, acts = pipe.run_with_cache_grad_one_step(
        prompt=prompts,
        positions_to_cache=[hook_name],
        timestep=timestep,
        latents=latents,
        guidance_scale=guidance_scale,
        unconditional=False,
    )
    return acts["output"][hook_name]


def expand_timestep_like_batch(timestep, batch_size: int, device: torch.device):
    if torch.is_tensor(timestep):
        t = timestep.to(device)
        if t.ndim == 0:
            t = t.repeat(batch_size)
        elif t.ndim == 1 and t.shape[0] == 1:
            t = t.repeat(batch_size)
        return t
    return torch.full((batch_size,), int(timestep), device=device, dtype=torch.long)


def unet_predict_noise(pipe, prompts, timestep, latents, device, dtype):
    prompt_embeds, _ = encode_prompts(pipe, prompts, device=device, dtype=dtype)
    t_batch = expand_timestep_like_batch(timestep, latents.shape[0], device=device)
    out = pipe.unet(latents, t_batch, encoder_hidden_states=prompt_embeds)
    if hasattr(out, "sample"):
        return out.sample
    if isinstance(out, dict):
        return out["sample"]
    return out[0]


@torch.no_grad()
def build_prompt_erase_target(
    pipe_ref,
    erase_prompts,
    preserve_prompts,
    timestep,
    latents,
    device,
    dtype,
    rng,
    mode: str = "neutral",
    anchor_strength: float = 0.5,
):
    neutral_prompts = [""] * len(erase_prompts)
    neutral_pred = unet_predict_noise(
        pipe=pipe_ref,
        prompts=neutral_prompts,
        timestep=timestep,
        latents=latents,
        device=device,
        dtype=dtype,
    )
    if mode == "neutral":
        return neutral_pred

    anchor_prompts = [preserve_prompts[rng.randrange(len(preserve_prompts))] for _ in range(len(erase_prompts))]
    anchor_pred = unet_predict_noise(
        pipe=pipe_ref,
        prompts=anchor_prompts,
        timestep=timestep,
        latents=latents,
        device=device,
        dtype=dtype,
    )
    return neutral_pred + float(anchor_strength) * (anchor_pred - neutral_pred)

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
    erase_targets,
    total_steps,
    save_path,
    generator,
    robust_erase_prompts=None,
):
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        robust_erase_prompts=robust_erase_prompts,
        robust_erase_fraction=args.robust_prompt_ratio,
        seed=args.seed,
    )

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    H = pipe.unet.config.sample_size
    W = pipe.unet.config.sample_size
    latent_channels = pipe.unet.config.in_channels

    pbar = tqdm(range(total_steps), desc="UNet erase+preserve")
    proto_tgt = None
    
    for step in pbar:
        n_erase = max(1, int(round(args.batch_size * args.erase_ratio)))
        n_preserve = max(1, args.batch_size - n_erase)
        prompts, erase_mask = pool.sample(n_erase=n_erase, n_preserve=n_preserve)
        erase_mask = erase_mask.to(device)

        if proto_tgt is None or step % args.proto_refresh_every == 0:
            proto_t = timesteps_all[random.randrange(len(timesteps_all))]
            perm = torch.randperm(len(preserve_prompts), generator=generator, device=device)[:8]
            ref_proto_prompts = [preserve_prompts[i] for i in perm.tolist()]
            proto_tgt = compute_proto_once(
                pipe=pipe,
                sae=sae,
                target_prompts=erase_targets,
                ref_prompts=ref_proto_prompts,
                timestep=proto_t,
                device=device,
                dtype=dtype,
                hook_name=args.hook_name,
                guidance_scale=args.guidance_scale,
                generator=generator,
            )

        t = timesteps_all[random.randrange(len(timesteps_all))]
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

        acts_cur = get_hook_acts(
            pipe=pipe,
            prompts=prompts,
            timestep=t,
            latents=x_t,
            hook_name=args.hook_name,
            guidance_scale=args.guidance_scale,
        )
        z_cur = sae.encode_sparse(acts_cur.to(device=sae.device, dtype=sae.dtype))
        z_cur = F.normalize(z_cur, dim=-1)
        erase_mask = erase_mask.repeat_interleave(acts_cur.shape[1], dim=0).unsqueeze(1)
        sim = z_cur @ proto_tgt.T
        erase_loss = (sim * erase_mask).sum() / (erase_mask.sum() + 1e-8)

        with torch.no_grad():
            acts_ref = get_hook_acts(
                pipe=pipe_ref,
                prompts=prompts,
                timestep=t,
                latents=x_t,
                hook_name=args.hook_name,
                guidance_scale=args.guidance_scale,
            )
        preserve_weight = 1.0 - erase_mask
        preserve_loss_raw = F.mse_loss(acts_cur.float(), acts_ref.float(), reduction="none")
        preserve_loss_raw = preserve_loss_raw.reshape(preserve_loss_raw.size(0), -1).mean(dim=-1)
        preserve_loss = (preserve_loss_raw * preserve_weight).sum() / (preserve_weight.sum() + 1e-8)

        prompt_erase_loss = torch.zeros((), device=device, dtype=torch.float32)
        if args.lambda_prompt_erase > 0 and n_erase > 0:
            erase_prompts_batch = prompts[:n_erase]
            erase_latents = x_t[:n_erase]
            noise_cur = unet_predict_noise(
                pipe=pipe,
                prompts=erase_prompts_batch,
                timestep=t,
                latents=erase_latents,
                device=device,
                dtype=dtype,
            )
            noise_tgt = build_prompt_erase_target(
                pipe_ref=pipe_ref,
                erase_prompts=erase_prompts_batch,
                preserve_prompts=preserve_prompts,
                timestep=t,
                latents=erase_latents,
                device=device,
                dtype=dtype,
                rng=pool.rng,
                mode=args.prompt_erase_mode,
                anchor_strength=args.anchor_strength,
            )
            prompt_erase_loss = F.mse_loss(noise_cur.float(), noise_tgt.float(), reduction="mean")

        loss = erase_loss + args.lambda_preserve * preserve_loss + args.lambda_prompt_erase * prompt_erase_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        pbar.set_postfix(
            loss=float(loss.detach().cpu()),
            erase=float(erase_loss.detach().cpu()),
            pres=float(preserve_loss.detach().cpu()),
            prompt=float(prompt_erase_loss.detach().cpu()),
        )

    torch.save(pipe.unet.state_dict(), save_path)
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
    current_concept = args.target_concept
    saved_tokens: Dict[str, str] = {}
    stage_dir = Path(args.save_dir) / "stage1_erase_nudity"
    stage_dir.mkdir(parents=True, exist_ok=True)

    for iteration in range(args.n_iterations):
        placeholder = f"<PEAK_{iteration}>"
        saved_tokens[str(iteration)] = placeholder
        round_dir = stage_dir / f"iter_{iteration:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_targets = build_erase_prompt_bank(pipe.tokenizer, args.target_concept, [current_concept], args.generic_prompt)

        print(f"\n[Stage1][{iteration}] erase current concept: {current_concept}")
        pipe = finetune_unet_with_sae_and_preserve(
            pipe=pipe,
            pipe_ref=pipe_ref,
            sae=sae,
            args=args,
            erase_prompts=erase_prompts,
            preserve_prompts=preserve_prompts,
            erase_targets=round_targets,
            total_steps=args.stage1_erase_steps,
            save_path=str(round_dir / "erased_unet.pt"),
            generator=generator,
            robust_erase_prompts=round_targets,
        )
        pipe.unet.load_state_dict(torch.load(str(round_dir / "erased_unet.pt"), map_location=args.device))

        if bool(args.save_eval_images):
            erase_eval_prompts = [args.target_concept,args.generic_prompt.format(args.target_concept)]
            render_and_save_eval_images(
                pipe=pipe,
                prompts=erase_eval_prompts,
                out_dir=str(round_dir / "eval_after_erase"),
                device=torch.device(args.device),
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                base_seed=args.eval_seed + iteration * 100,
            )

        print(f"[Stage1][{iteration}] train placeholder embedding from initializer '{args.initializer_token}' -> {placeholder}")
        pipe = train_placeholder_embedding(
            pipe=pipe,
            placeholder_token=placeholder,
            initializer_token=args.initializer_token,
            train_data_dir=args.ti_train_data_dir,
            lr=args.ci_lr,
            save_path=str(round_dir / "ci_text_encoder.pt"),
            device=torch.device(args.device),
            max_train_steps=args.ti_max_train_steps,
            resolution=args.ti_resolution,
            learnable_property=args.learnable_property,
            scale_lr=True,
            iteration=iteration,
            num_iterations=args.n_iterations,
            center_crop=args.center_crop,
        )

        if bool(args.save_eval_images):
            attack_eval_prompts = [placeholder,args.generic_prompt.format(placeholder)]
            render_and_save_eval_images(
                pipe=pipe,
                prompts=attack_eval_prompts,
                out_dir=str(round_dir / "eval_after_attack"),
                device=torch.device(args.device),
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                base_seed=args.eval_seed + iteration * 100,
            )
        current_concept = placeholder

    meta_path = stage_dir / "ste_tokens.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(saved_tokens, f, ensure_ascii=False, indent=2)
    return pipe, saved_tokens


def stage2_joint_erase(
    pipe,
    pipe_ref,
    sae,
    args,
    erase_prompts,
    preserve_prompts,
    learned_tokens,
    generator,
):
    final_targets = build_erase_prompt_bank(
        tokenizer=pipe.tokenizer,
        base_target_concept=args.target_concept,
        learned_tokens=learned_tokens,
        generic_prompt=args.generic_prompt,
    )
    final_path = Path(args.save_dir) / "final_unet.pt"
    pipe = finetune_unet_with_sae_and_preserve(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        erase_targets=final_targets,
        total_steps=args.stage2_steps,
        save_path=str(final_path),
        generator=generator,
        robust_erase_prompts=final_targets,
    )
    torch.save(pipe.text_encoder.state_dict(), Path(args.save_dir) / "final_text_encoder.pt")
    with open(Path(args.save_dir) / "final_targets.json", "w", encoding="utf-8") as f:
        json.dump({"targets": final_targets, "learned_tokens": learned_tokens}, f, ensure_ascii=False, indent=2)

    if bool(args.save_eval_images):
        final_eval_prompts = build_stage2_eval_prompts(
            tokenizer=pipe.tokenizer,
            base_target_concept=args.target_concept,
            learned_tokens=learned_tokens,
            generic_prompt=args.generic_prompt,
            max_adv_tokens=args.eval_max_final_tokens,
        )
        render_and_save_eval_images(
            pipe=pipe,
            prompts=final_eval_prompts,
            out_dir=str(Path(args.save_dir) / "final_eval"),
            device=torch.device(args.device),
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            base_seed=args.eval_seed + 9000,
        )
    return pipe


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str,default="/data/jiangman/sae-ckpts/new_target/i2p_only/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_1.0_1.0/step-00200000")      # Sae.save_to_disk 目录
    ap.add_argument("--hook_name", type=str,default="unet.up_blocks.1.attentions.1") 
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")
    ap.add_argument("--target_type", type=str, default="auto", choices=["auto", "nudity", "object", "style"])
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/ckpts_6e-5")

    # stereo-like embedding attack side
    ap.add_argument("--initializer_token", type=str, default="person")
    ap.add_argument("--ti_train_data_dir", type=str, default="/data/jiangman/stereo/data/images/train/nudity")
    ap.add_argument("--generic_prompt", type=str, default="a photo of {}")
    ap.add_argument("--learnable_property", type=str, default="object")
    ap.add_argument("--center_crop", action="store_true")
    ap.add_argument("--ti_resolution", type=int, default=512)
    ap.add_argument("--ti_max_train_steps", type=int, default=3000)
    ap.add_argument("--n_iterations", type=int, default=2)
    ap.add_argument("--ci_lr", type=float, default=5e-3)

    # unet erase + preserve side
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--erase_ratio", type=float, default=0.5)
    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-u", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=6e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--lambda_preserve", type=float, default=0.1)
    ap.add_argument("--lambda_prompt_erase", type=float, default=1.0)
    ap.add_argument("--robust_prompt_ratio", type=float, default=0.5)
    ap.add_argument("--prompt_erase_mode", type=str, default="neutral", choices=["neutral", "anchor"])
    ap.add_argument("--anchor_strength", type=float, default=0.5)
    ap.add_argument("--stage1_erase_steps", type=int, default=500)
    ap.add_argument("--stage2_steps", type=int, default=2000)
    ap.add_argument("--proto_refresh_every", type=int, default=25)

    # stereo-style minimal image evaluation
    ap.add_argument("--save_eval_images", type=int, default=1)
    ap.add_argument("--eval_seed", type=int, default=1234)
    ap.add_argument("--eval_max_final_tokens", type=int, default=2)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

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
    target_type = get_target_type(args.target_concept, args.target_type)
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
    learned_tokens = list(saved_tokens.values())
    pipe = stage2_joint_erase(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        erase_prompts=erase_prompts,
        preserve_prompts=preserve_prompts,
        learned_tokens=learned_tokens,
        generator=g_train,
    )

    print("Done.")
    print(f"Learned tokens: {learned_tokens}")
    print(f"Saved to: {args.save_dir}")


if __name__ == "__main__":
    main()


'''
CUDA_VISIBLE_DEVICES=1 python scripts/fine_tune_unet.py \
    --sae_dir /data/jiangman/sae-ckpts/new_target/i2p_only/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_1.0_1.0/step-00200000 \
    --target_concept nudity \
    --hook_name unet.up_blocks.1.attentions.1 \
    --lambda_erase 1.0 \
    --lambda_preserve 0.1 
'''