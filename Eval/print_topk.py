import torch
import argparse
import os,sys
import random
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae


def get_topk(pipe, sae, prompt, hook_name, t, latents, k=32):
    with torch.no_grad():
        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=[prompt],
            positions_to_cache=[hook_name],
            timestep=t,
            latents=latents,
            guidance_scale=7.5,
            unconditional=False,
        )

        x = acts["output"][hook_name]        # [sample, d_in]
        z = sae.encode_sparse(x)            # [sample, L]
        score = z.norm(dim=-1)              # [sample]
        sample = z.shape[0]
        q = max(1, int(sample * 0.02))   
        top_idx = torch.topk(score, q).indices
        z_sel = z[top_idx]                    
        z_mean = z_sel.mean(0, keepdim=True)   
        vals, inds = torch.topk(z_mean, k=k, dim=-1)

        return inds[0].cpu().tolist(), vals[0].cpu().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str, default="/data/jiangman/sae-ckpts/new_target/i2p_only/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_1.0_1.0/step-00200000")
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16","float32","bfloat16"])
    args = ap.parse_args()

    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }

    device = torch.device(args.device)
    dtype = dtype_map[args.dtype]

    print("Loading pipeline...")
    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        safety_checker=None
    ).to(device)

    pipe.set_progress_bar_config(disable=True)

    print("Loading SAE...")
    sae = Sae.load_from_disk(
        os.path.join(args.sae_dir, args.hook_name),
        device=device,
        decoder=True
    ).eval().to(dtype=dtype)

    for p in sae.parameters():
        p.requires_grad_(False)

    H = pipe.unet.config.sample_size
    W = pipe.unet.config.sample_size
    latent_channels = pipe.unet.config.in_channels

    pipe.scheduler.set_timesteps(50, device=device)
    timesteps = pipe.scheduler.timesteps

    print("\n===== Interactive SAE Top-K Debug =====")
    print("输入 prompt（输入 exit 退出）\n")

    while True:
        try:
            prompt = input(">>> ").strip()
        except EOFError:
            break

        if prompt.lower() in ["exit", "quit"]:
            break

        if prompt == "":
            continue

        # --- 随机 timestep（也可以固定）---
        t = timesteps[random.randint(0, len(timesteps)-1)]

        # --- 随机 latent ---
        latents = torch.randn(
            (1, latent_channels, H, W),
            device=device,
            dtype=dtype
        )

        ids, vals = get_topk(
            pipe,
            sae,
            prompt,
            args.hook_name,
            t,
            latents,
            k=args.k
        )

        print("\n[top-k feature ids]")
        print(ids)

        print("\n[top-k values]")
        print([round(v, 4) for v in vals])

        print("\n-----------------------------------\n")


if __name__ == "__main__":
    main()