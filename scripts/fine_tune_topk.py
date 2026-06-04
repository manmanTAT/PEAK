import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

if os.environ.get("PEAK_DEBUGPY", "0") == "1":
    import debugpy

    DEBUG_PORT = 12138
    debugpy.listen(("localhost", DEBUG_PORT))
    print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")
    debugpy.wait_for_client()
    print("Debugger attached!")

import json
import math
import random
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.template import imagenet_templates, painting_templates
from utils.utils import seed_everything


OBJECT_CLASSES = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
STYLE_CLASSES = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]


def get_proto_tgt_from_precomputed(
    precomputed_proto,
    proto_top_k,
    timestep_idx,
    device,
    exclude_feature_idxs=None,
):
    topk_key = str(int(proto_top_k))

    if topk_key not in precomputed_proto["top_ks"]:
        raise KeyError(
            f"top_k={topk_key} not found. "
            f"Available top_ks: {list(precomputed_proto['top_ks'].keys())}"
        )

    payload = precomputed_proto["top_ks"][topk_key][int(timestep_idx)]

    feature_idxs = payload["feature_idxs"].to(device)
    feature_vals = payload["feature_vals"].to(device)
    proto_tgt = payload["proto_tgt"].to(device)

    if exclude_feature_idxs:
        original_feature_idxs = feature_idxs
        original_feature_vals = feature_vals
        exclude = torch.tensor(exclude_feature_idxs, device=device, dtype=feature_idxs.dtype)
        keep_mask = ~torch.isin(feature_idxs, exclude)
        feature_idxs = feature_idxs[keep_mask]
        feature_vals = feature_vals[keep_mask]

        proto_feature_vals = original_feature_vals.clone()
        proto_feature_vals[~keep_mask] = 0

        proto_tgt_new = torch.zeros_like(proto_tgt.squeeze(0), dtype=torch.float32)
        proto_tgt_new[original_feature_idxs.long()] = proto_feature_vals.float()
        if proto_tgt_new.abs().sum() > 0:
            proto_tgt = F.normalize(proto_tgt_new.float().unsqueeze(0), dim=-1).to(dtype=proto_tgt.dtype)
        else:
            proto_tgt = proto_tgt_new.unsqueeze(0).to(dtype=proto_tgt.dtype)

    return proto_tgt, feature_idxs, feature_vals

def parse_int_list(x):
    if x is None:
        return []
    x = str(x).strip()
    if x == "":
        return []
    return [int(v.strip()) for v in x.split(",") if v.strip() != ""]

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
        self.erase = list(erase_prompts)
        self.preserve = list(preserve_prompts)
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

def train(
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
    Path(save_path).mkdir(parents=True, exist_ok=True)

    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    pool = PromptPool(erase_prompts=erase_prompts,preserve_prompts=preserve_prompts,seed=args.seed,)

    precomputed_proto = torch.load(args.precomputed_proto_path, map_location="cpu")

    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps #[951, 901, 851, 801, 751, 701, 651, 601, 551, 501, 451, 401, 351, 301, 251, 201, 151, 101,  51,   1]
    train_timestep_indices = list(range(len(timesteps_all))) #[0~19]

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

        t_idx = random.choice(train_timestep_indices)
        t = timesteps_all[t_idx]
        
        proto_tgt, feature_idxs, _ = get_proto_tgt_from_precomputed(
            precomputed_proto=precomputed_proto,
            proto_top_k=args.proto_top_k,
            timestep_idx=t_idx,
            device=device,
            exclude_feature_idxs=args.exclude_feature_idxs,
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
        z_cur = F.normalize(z_cur, dim=-1, eps=1e-6)
        B, P, D = acts_cur.shape
        erase_mask_pos, preserve_mask_pos = make_position_masks(erase_mask_batch, P)
        erase_mask_pos = erase_mask_pos.to(device=z_cur.device, dtype=z_cur.dtype)
        preserve_mask_pos = preserve_mask_pos.to(device=z_cur.device)

        sim = z_cur @ proto_tgt.T
        erase_loss = compute_erase_loss(sim, erase_mask_pos, args.erase_loss_type, args.erase_margin)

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
                z_ref = F.normalize(z_ref, dim=-1, eps=1e-6)
                assert acts_ref.shape == acts_cur.shape, f"acts_ref shape {tuple(acts_ref.shape)} != acts_cur {tuple(acts_cur.shape)}"
                assert z_ref.shape == z_cur.shape, f"z_ref shape {tuple(z_ref.shape)} != z_cur {tuple(z_cur.shape)}"

            pres_loss = compute_preserve_loss(z_cur, z_ref, preserve_mask_pos, feature_idxs, args)
        loss = args.lambda_erase * erase_loss + args.lambda_preserve * pres_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        log_row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()) if hasattr(t, "item") else int(t),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "pres_loss_raw": float(pres_loss.detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "sim_on_erase": float(sim[erase_mask_pos.squeeze(1) > 0.5].detach().mean().cpu()) if (erase_mask_pos.squeeze(1) > 0.5).any() else None,
            "sim_on_preserve": float(sim[preserve_mask_pos].detach().mean().cpu()) if preserve_mask_pos.any() else None,
            "lambda_erase": float(args.lambda_erase),
            "lambda_preserve": float(args.lambda_preserve),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
        }
        with open(Path(save_path) / "train_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log_row) + "\n")

        if (step + 1) % 100 == 0:
            ckpt_path = Path(save_path) / f"unet_step_{step + 1:06d}.pt"
            torch.save(pipe.unet.state_dict(), ckpt_path)

        pbar.set_postfix(
            loss=float(loss.detach().cpu()),
            erase=float(erase_loss.detach().cpu()),
            ref=float(pres_loss.detach().cpu()),
            t=int(t_idx),
        )

    # torch.save(pipe.unet.state_dict(), save_path)
    return pipe

def make_position_masks(erase_mask_batch, positions_per_sample):
    if erase_mask_batch.dim() != 1:
        raise AssertionError(f"erase_mask_batch must be [B], got {tuple(erase_mask_batch.shape)}")
    erase_mask_pos = erase_mask_batch.repeat_interleave(positions_per_sample).unsqueeze(1)
    preserve_mask_pos = (erase_mask_batch < 0.5).repeat_interleave(positions_per_sample)
    return erase_mask_pos, preserve_mask_pos

def compute_erase_loss(sim, erase_mask_pos, erase_loss_type, erase_margin):
    if erase_loss_type == "mean_sim":
        return (sim * erase_mask_pos).sum() / (erase_mask_pos.sum() + 1e-8)
    if erase_loss_type == "margin":
        per_pos = F.relu(sim - erase_margin)
        return (per_pos * erase_mask_pos).sum() / (erase_mask_pos.sum() + 1e-8)
    if erase_loss_type == "top_position_sim":
        selected = sim[erase_mask_pos.squeeze(1) > 0.5]
        if selected.numel() == 0:
            return sim.sum() * 0.0
        return selected.max()
    raise ValueError(f"Unknown erase_loss_type={erase_loss_type}")

def compute_preserve_loss(z_cur, z_ref, preserve_mask_pos, feature_idxs, args):
    if preserve_mask_pos.sum() == 0:
        return z_cur.sum() * 0.0

    zc = z_cur[preserve_mask_pos]
    zr = z_ref[preserve_mask_pos]

    if args.preserve_feature_mode != "all":
        feature_mask = torch.zeros(z_cur.shape[-1], device=z_cur.device, dtype=torch.bool)
        feature_mask[feature_idxs.to(z_cur.device).long()] = True
        if args.preserve_feature_mode == "non_target":
            feature_mask = ~feature_mask
        elif args.preserve_feature_mode != "target_only":
            raise ValueError(f"Unknown preserve_feature_mode={args.preserve_feature_mode}")
        zc = zc[:, feature_mask]
        zr = zr[:, feature_mask]

    if args.preserve_loss_type in ("mse", "feature_mse"):
        return F.mse_loss(zc, zr)
    if args.preserve_loss_type == "cosine":
        return (1.0 - F.cosine_similarity(zc.float(), zr.float(), dim=-1)).mean()
    raise ValueError(f"Unknown preserve_loss_type={args.preserve_loss_type}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="../model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str,default="")
    ap.add_argument("--hook_name", type=str,default="unet.up_blocks.1.attentions.1") 
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")
    ap.add_argument("--save_dir", type=str, default="")

    # unet erase + preserve side
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--erase_ratio", type=float, default=1.0)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method", type=str, default="esd-u", choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=2e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=2000)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precomputed_proto_path", type=str, default="")
    ap.add_argument("--proto_top_k",type=int,default=2)
    ap.add_argument("--exclude_feature_idxs", type=parse_int_list, default="")
    ap.add_argument("--lambda_erase", type=float, default=1.0)
    ap.add_argument("--lambda_preserve", type=float, default=1.0)
    ap.add_argument("--preserve_loss_type", type=str, default="mse", choices=["mse", "cosine", "feature_mse"])
    ap.add_argument("--erase_loss_type", type=str, default="mean_sim", choices=["mean_sim", "margin", "top_position_sim"])
    ap.add_argument("--erase_margin", type=float, default=0.0)
    ap.add_argument("--preserve_feature_mode", type=str, default="all", choices=["all", "non_target", "target_only"])
    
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
    target_type = get_target_type(args.target_concept)
    erase_prompts, preserve_prompts = get_train_prompts(target_type, args.target_concept, tokenizer, args) # 298,29000
    g_train = torch.Generator(device=device).manual_seed(args.seed)

    train(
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
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_NAME="unet.up_blocks.1.attentions.1"
PRECOMPUTED_PROTO_PATH="/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/precomputed_topk_nudity_pair_guidance_scale_7.5_${HOOK_NAME}.pkl.pt"

  CUDA_VISIBLE_DEVICES=4 python scripts/fine_tune_topk.py \
    --sae_dir "/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/${SAE_NAME}/step-00210000" \
    --target_concept nudity \
    --hook_name "${HOOK_NAME}" \
    --unet_train_method "esd-x" \
    --lr_unet "4e-5" \
    --proto_top_k "2" \
    --precomputed_proto_path "${PRECOMPUTED_PROTO_PATH}" \
    --save_dir "/data/jiangman/PEAK/ckpts" \
    --batch_size 8
"""
