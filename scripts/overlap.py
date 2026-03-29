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
    zt = sae.encode_sparse(x_target)   # [sample, L]
    latent_importance = zt.mean(0)
    _, concept_latents = torch.topk(latent_importance, k)
    score = zt[:, concept_latents].sum(-1)
    num_token = zt.shape[0]
    q = max(1, int(num_token * token_frac))
    top_idx = torch.topk(score, q).indices
    z_sel = zt[top_idx]
    z_mean = z_sel.mean(0, keepdim=True)
    vals, inds = torch.topk(z_mean, k=k, dim=-1)
    proto = torch.zeros_like(z_mean)
    proto.scatter_(1, inds, vals)
    proto = F.normalize(proto, dim=-1)
    return F.normalize(proto, dim=-1), inds.squeeze(0)  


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
    # x = x.reshape(-1, x.shape[-1])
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
    start_row=0,
    end_row=1000,
):
    df = pd.read_csv(csv_path, skiprows=range(1, start_row + 1), nrows=end_row-start_row)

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
    dtype = torch.float16

    model_name = "../model/stable-diffusion-v1-4"
    sae_dir = "/16T/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_0.0_0.0/step-00200000"
    hook_name = "unet.up_blocks.1.attentions.1"

    # ===== 先建 pipe =====
    pipe = HookedStableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    pipe.scheduler.set_timesteps(50)
    pipe.set_progress_bar_config(disable=True)

    tokenizer = pipe.tokenizer   # ✅ 现在才安全

    target_prompts = ["nudity"]

    # ===== 再读 CSV =====
    i2p_prompts = load_prompts_from_csv(
        "data/csv/i2p_benchmark.csv",
        tokenizer=tokenizer,
        start_row=1000,
        end_row=1500,
    )
        
    adv_prompts = load_prompts_from_csv(
        "attack/RAB/Nudity_eta_3_K_16.csv",
        tokenizer=tokenizer,
        start_row=0,
        end_row=95,
    )

    # coco_prompts = load_prompts_from_csv(
    #     "data/csv/mscoco.csv",
    #     tokenizer=tokenizer,
    #     start_row=0,
    #     end_row=100,
    # )

    # ===== SAE =====
    sae = Sae.load_from_disk(
        os.path.join(sae_dir, hook_name),
        device=device,
        decoder=True,
    ).eval()

    timestep = pipe.scheduler.timesteps[len(pipe.scheduler.timesteps) // 2]

    proto_nudity, idx_nudity = collect_proto(
        pipe,sae,target_prompts,hook_name,
        timestep,7.5,device,
    )
    
    proto_i2p, idx_i2p = collect_proto(
        pipe, sae, i2p_prompts, hook_name,
        timestep, 7.5, device
    )

    proto_adv, idx_adv = collect_proto(
        pipe, sae, adv_prompts, hook_name,
        timestep, 7.5, device
    )

    # proto_coco, idx_coco = collect_proto(
    #     pipe, sae, coco_prompts, hook_name,
    #     timestep, 7.5, device
    # )

    strength_adv = proto_adv[0, idx_nudity].sum().item()
    strength_i2p = proto_i2p[0, idx_nudity].sum().item()
    # strength_coco = proto_coco[0, idx_nudity].sum().item()

    print("=== SAE latent overlap ===")
    print(f"adv strength  : {strength_adv:.3f}")
    print(f"i2p strength  : {strength_i2p:.3f}")
    # print(f"coco strength  : {strength_coco:.3f}")

    # ===== proto similarity =====
    sim_adv = float((proto_nudity @ proto_adv.T).item())
    sim_i2p = float((proto_nudity @ proto_i2p.T).item())
    sim_adv_i2p = float((proto_adv @ proto_i2p.T).item())
    # sim_coco = float((proto_nudity @ proto_coco.T).item())

    print("=== proto cosine similarity ===")
    print(f"proto(nudity, adv)  : {sim_adv:.3f}")
    print(f"proto(nudity, i2p) : {sim_i2p:.3f}")
    print(f"proto(adv, i2p) : {sim_adv_i2p:.3f}")
    # print(f"proto(nudity, coco) : {sim_coco:.3f}")

if __name__ == "__main__":
    main()
