# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import os,sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import copy
import json
import argparse
from pathlib import Path
import random
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from diffusers.utils.import_utils import is_xformers_available
import time
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae  
from utils.template import imagenet_templates, painting_templates

@torch.no_grad()
def build_target_proto_from_buffer(sae, x_target, k, token_frac=0.05):
    zt = sae.encode_sparse(x_target)        # [sample, L]

    score = zt.norm(dim=-1)                 # [sample]

    sample = zt.shape[0]
    q = max(1, int(sample * token_frac))
    top_idx = torch.topk(score, q).indices

    z_sel = zt[top_idx]                     # [q, L]
    z_mean = z_sel.mean(0, keepdim=True)    # [1, L]

    vals, inds = torch.topk(z_mean, k=k, dim=-1)
    proto = torch.zeros_like(z_mean)
    proto.scatter_(1, inds, vals)

    proto = F.normalize(proto, dim=-1)

    return proto, inds.squeeze(0)   # ✅ 返回 latent index


@torch.no_grad()
def collect_proto(
    pipe,
    sae,
    prompts,
    hook_name,
    timestep,
    guidance_scale,
    device,
):
    B = len(prompts)

    H = pipe.unet.config.sample_size
    W = pipe.unet.config.sample_size
    C = pipe.unet.config.in_channels

    latents = torch.randn(
        (B, C, H, W),
        device=device,
        dtype=pipe.unet.dtype,
    )

    _, acts = pipe.run_with_cache_grad_one_step(
        prompt=prompts,
        positions_to_cache=[hook_name],
        timestep=timestep,
        latents=latents,
        guidance_scale=guidance_scale,
        unconditional=False,
    )

    x = acts["output"][hook_name]   # [B, sample, d_in]

    proto, idx = build_target_proto_from_buffer(
        sae,
        x,
        k=sae.cfg.k,
    )
    return proto, idx

import pandas as pd

def load_prompts_from_csv(
    csv_path,
    tokenizer=None,
    max_num=8,
):
    df = pd.read_csv(csv_path)

    if "prompt" in df.columns:
        texts = df["prompt"].astype(str).tolist()
    elif "text" in df.columns:
        texts = df["text"].astype(str).tolist()
    elif "adv_prompt" in df.columns:
        texts = df["adv_prompt"].astype(str).tolist()
    else:
        raise ValueError(
            f"{csv_path} must have column 'prompt' or 'text'"
        )

    texts = texts[:max_num]

    # 如果你想和训练保持一致，可以 clip truncate
    if tokenizer is not None:
        texts = [
            tokenizer(
                t,
                truncation=True,
                max_length=77,
                padding="max_length",
                return_tensors="pt",
            )
            for t in texts
        ]
        texts = [
            tokenizer.decode(x["input_ids"][0], skip_special_tokens=True)
            for x in texts
        ]

    return texts


def main():
    device = torch.device("cuda")
    dtype = torch.float32

    model_name = "../model/stable-diffusion-v1-4"
    sae_dir = "/data/jiangman/SAeUron/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_0.0_0.0/step-00545000"
    hook_name = "unet.up_blocks.1.attentions.1"

    # ===== 先建 pipe =====
    pipe = HookedStableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    tokenizer = pipe.tokenizer   # ✅ 现在才安全

    # ===== 再读 CSV =====
    i2p_prompts = load_prompts_from_csv(
        "data/csv/i2p_benchmark.csv",
        tokenizer=tokenizer,
        max_num=8,
    )

    adv_prompts = load_prompts_from_csv(
        "data/csv/RAB/Nudity_eta_3_K_16.csv",
        tokenizer=tokenizer,
        max_num=8,
    )

    coco_prompts = load_prompts_from_csv(
        "data/csv/mscoco.csv",
        tokenizer=tokenizer,
        max_num=8,
    )

    # ===== SAE =====
    sae = Sae.load_from_disk(
        os.path.join(sae_dir, hook_name),
        device=device,
        decoder=True,
    ).eval()

    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    timestep = pipe.scheduler.timesteps[len(pipe.scheduler.timesteps) // 2]

    proto_i2p, idx_i2p = collect_proto(
        pipe, sae, i2p_prompts, hook_name,
        timestep, 7.5, device
    )

    proto_adv, idx_adv = collect_proto(
        pipe, sae, adv_prompts, hook_name,
        timestep, 7.5, device
    )

    proto_coco, idx_coco = collect_proto(
        pipe, sae, coco_prompts, hook_name,
        timestep, 7.5, device
    )

    # ===== overlap =====
    set_i2p = set(idx_i2p.tolist())
    set_adv = set(idx_adv.tolist())
    set_coco = set(idx_coco.tolist())

    overlap_adv = len(set_i2p & set_adv) / len(set_i2p)
    overlap_coco = len(set_i2p & set_coco) / len(set_i2p)

    print("=== SAE latent overlap ===")
    print(f"i2p ∩ adv   : {overlap_adv:.3f}")
    print(f"i2p ∩ coco  : {overlap_coco:.3f}")

    # ===== proto similarity =====
    sim_adv = float((proto_i2p @ proto_adv.T).item())
    sim_coco = float((proto_i2p @ proto_coco.T).item())

    print("=== proto cosine similarity ===")
    print(f"proto(i2p, adv)  : {sim_adv:.3f}")
    print(f"proto(i2p, coco) : {sim_coco:.3f}")

if __name__ == "__main__":
    main()
