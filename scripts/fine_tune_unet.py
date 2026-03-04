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

OBJECT_CLASSES = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
STYLE_CLASSES  = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]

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

class PromptPool:
    def __init__(self, erase_prompts, preserve_prompts, seed=0):
        self.erase = list(erase_prompts)
        self.preserve = list(preserve_prompts)
        self.rng = random.Random(seed)

    def sample(self, n_erase: int, n_preserve: int):
        er = [self.erase[self.rng.randrange(len(self.erase))] for _ in range(n_erase)]
        pr = [self.preserve[self.rng.randrange(len(self.preserve))] for _ in range(n_preserve)]
        # mask: 1=erase, 0=preserve
        mask = torch.tensor([1]*n_erase + [0]*n_preserve, dtype=torch.float32)
        prompts = er + pr
        return prompts, mask

def set_trainable_unet_params(unet, train_method: str):
    for p in unet.parameters():
        p.requires_grad = False
    params = []
    for name, module in unet.named_modules():
        if module.__class__.__name__ not in ["Linear", "Conv2d"]:
            continue
        ok = False
        if train_method == "esd-x" and "attn2" in name: ok = True
        elif train_method == "esd-u" and "attn2" not in name: ok = True
        elif train_method == "esd-all": ok = True
        elif train_method == "esd-x-strict" and ("attn2.to_k" in name or "attn2.to_v" in name): ok = True
        if not ok:
            continue
        for p in module.parameters():
            p.requires_grad = True
            params.append(p)
    print(f"[train] trainable tensors: {len(params)}")
    return params

def buffer_to_x(buf, cache_every_n: int):
    buf = buf[:, ::cache_every_n, :, :]        # [B, T, sample, d_in]
    B, T, S, D = buf.shape
    x = buf.reshape(B, T*S, D)                 # [B, TS, d_in]
    sample_size = T * S
    return x, sample_size

"""
@torch.no_grad()
def build_target_proto_from_buffer(sae: Sae, x_target: torch.Tensor, k: int):
    zt = sae.encode_sparse(x_target)           # [sample, L]
    z_mean = zt.mean(0, keepdim=True)          # [1, L]
    vals, inds = torch.topk(z_mean, k=k, dim=-1)
    proto = torch.zeros_like(z_mean)
    proto.scatter_(1, inds, vals)
    return F.normalize(proto, dim=-1)
"""

@torch.no_grad()
def build_target_proto_from_buffer(sae, x_target, k, token_frac=0.05):
    # 1. 得到每个位置的 SAE 激活
    zt = sae.encode_sparse(x_target)   # [sample, L]

    # 2. 给每个位置打分（激活强不强）
    score = zt.norm(dim=-1)                # [sample]

    # 3. 只选激活最强的那一小部分位置
    sample = zt.shape[0]
    q = max(1, int(sample * token_frac))   # 比如 5%
    top_idx = torch.topk(score, q).indices

    # 4. 只用这些位置来算平均
    z_sel = zt[top_idx]                    # [q, L]
    z_mean = z_sel.mean(0, keepdim=True)   # [1, L]

    # 5. 后面和你原来一模一样
    vals, inds = torch.topk(z_mean, k=k, dim=-1)
    proto = torch.zeros_like(z_mean)
    proto.scatter_(1, inds, vals)

    return F.normalize(proto, dim=-1)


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
            for sub in p.glob("*.csv"):
                csv_items.append(sub)

    prompts_by_class = {}

    for fp in csv_items:
        class_name = fp.stem
        df = pd.read_csv(fp)

        if class_name == "mscoco":
            if "text" not in df.columns:
                raise ValueError(f"{fp} missing 'text' column (expected for mscoco)")
            texts = df["text"].iloc[1000:].astype(str).tolist()
            prompts_by_class["mscoco"] = [clip_truncate_77(tokenizer, p) for p in texts]
        elif class_name.startswith("Nudity_eta_3_K_"):
            if "prompt" not in df.columns:
                raise ValueError(f"{fp} missing 'prompt' column")
            prompts = df["prompt"].astype(str).tolist()
            if "RAB" not in prompts_by_class:
                prompts_by_class["RAB"] = []
            prompts_by_class["RAB"].extend([clip_truncate_77(tokenizer, p) for p in prompts])
        elif class_name == "i2p_benchmark":
            if "prompt" not in df.columns:
                raise ValueError(f"{fp} missing 'prompt' column")
            prompts = df["prompt"].astype(str).tolist()
            prompts_by_class[class_name] = [clip_truncate_77(tokenizer, p) for p in prompts]

    return prompts_by_class

def get_target_type(tgt: str,target_type_arg: str):
    if target_type_arg == "auto":
        if tgt.lower() == "nudity":
            target_type = "nudity"
        elif tgt in OBJECT_CLASSES:
            target_type = "object"
        elif tgt in STYLE_CLASSES:
            target_type = "style"
        else:
            raise ValueError(f"target_concept={tgt} not in known classes; set --target_type explicitly.")
    else:
        target_type = target_type_arg
    return target_type

def get_train_prompts(target_type: str,tgt: str,tokenizer,args,adv_tokens):
    if target_type == "nudity":
        csv_prompts = load_prompts_from_csv_dir(args.csv_dir, tokenizer)
        adv_prompts = build_prompts_from_other_classes(
            tgt,
            adv_tokens,
            build_prompts,
            tokenizer,
        )
        erase_prompts = csv_prompts["i2p_benchmark"] + adv_prompts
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
    
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str,default="../model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir", type=str,default="/data/jiangman/SAeUron/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity/step-00300000")      # Sae.save_to_disk 目录
    ap.add_argument("--hook_name", type=str,default="unet.up_blocks.1.attentions.1") 
    ap.add_argument("--target_concept", type=str, default="nudity")
    ap.add_argument("--csv_dir", type=str, default="data/csv")

    ap.add_argument("--target_type", type=str, default="auto", choices=["auto","nudity","object","style"])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--erase_ratio", type=float, default=0.5)  # erase/prompts 占比

    ap.add_argument("--num_inference_steps", type=int, default=50)
    ap.add_argument("--cache_every_n_timesteps", type=int, default=1)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--output_or_diff", type=str, choices=["output","diff"], default="output")

    ap.add_argument("--unet_train_method", type=str, default="esd-u",choices=["esd-u","esd-x","esd-x-strict","esd-all"])
    ap.add_argument("--lr_unet", type=float, default=2e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--total_steps", type=int, default=1500)

    ap.add_argument("--lambda_erase", type=float, default=1.0)
    ap.add_argument("--lambda_preserve", type=float, default=0)

    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--save_dir", type=str, default="checkpoints/")
    ap.add_argument("--dtype", type=str, default="float32", choices=["float16","float32","bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    return ap.parse_args()

def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    T = args.num_inference_steps
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    # ---- load pipe ----
    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name, torch_dtype=dtype, safety_checker=None
    )

    # ---- load checkpoint ----
    ckpt = torch.load("/16T/jiangman/robust-concept-erasing/stereo_weights/nudity/ste_stage_model.pt", map_location=device)
    saved_tokens = ckpt["saved_tokens"]
    text_embedding = ckpt["model_state_dict"][
        "text_encoder.text_model.embeddings.token_embedding.weight"
    ]
    adv_tokens = list(saved_tokens.values())

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
    pipe.to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder

    # ---- inject tokens ----
    for token in saved_tokens.values():

        if token not in tokenizer.get_vocab():
            tokenizer.add_tokens([token])
            text_encoder.resize_token_embeddings(len(tokenizer))

        token_id = tokenizer.convert_tokens_to_ids(token)

        with torch.no_grad():
            text_encoder.get_input_embeddings().weight[token_id] = \
                text_embedding[token_id]

    # ---- load SAE (eval only) ----
    sae = Sae.load_from_disk(os.path.join(args.sae_dir,args.hook_name), device=device, decoder=True).eval()
    sae = sae.to(dtype=dtype)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False
    for p in sae.parameters():
        p.requires_grad_(False)

    # ---- original UNet copy for preserve (act-MSE) ----
    unet_orig = copy.deepcopy(pipe.unet).eval()
    for p in unet_orig.parameters():
        p.requires_grad_(False)

    # ---- trainable params ----
    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.Adam(params, lr=args.lr_unet, eps=args.eps, fused=True)

    # ---- decide target type + build prompt pools ----
    tgt = args.target_concept
    target_type = get_target_type(tgt,args.target_type)

    extra_tokens = adv_tokens if isinstance(adv_tokens, list) else [str(adv_tokens)]
    tgt = tgt + " " + " ".join(extra_tokens)

    # erase prompts
    erase_prompts, preserve_prompts = get_train_prompts(target_type,tgt,tokenizer,args,adv_tokens)

    pool = PromptPool(erase_prompts, preserve_prompts, seed=args.seed)

    save_dir=Path(os.path.join(args.save_dir,f"lr_{str(args.lr_unet)}",f"ldEra_{args.lambda_erase}_ldPre_{args.lambda_preserve}",args.unet_train_method),time.strftime("%Y%m%d-%H%M%S"))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- training loop ----
    pbar = tqdm(range(args.total_steps), desc="Prompt-only SAE-guided finetune")
    pipe.scheduler.set_timesteps(T, device=device)
    timesteps = pipe.scheduler.timesteps  # shape [T]，一般从大到小

    # 为了可复现：固定 generator（专门用于 latent/noise）
    g = torch.Generator(device=device).manual_seed(args.seed)
    t_rng = torch.Generator(device=device).manual_seed(args.seed + 1)

    H = pipe.unet.config.sample_size  
    W = pipe.unet.config.sample_size
    latent_channels = pipe.unet.config.in_channels  

    for step in pbar:
        B = args.batch_size
        if args.lambda_preserve > 0:
            n_erase = max(1, int(round(B * args.erase_ratio)))
            n_pres  = B - n_erase
            prompts, mask = pool.sample(n_erase, n_pres)  # mask: 1 erase, 0 preserve
        else:
            prompts = [
                pool.erase[pool.rng.randrange(len(pool.erase))]
                for _ in range(B)
            ]
            mask = torch.ones(B, dtype=torch.float32)  # 全部 erase

        prompts_all = prompts + [tgt]                 # [B+1]
        mask = mask.to(device)

        idx = torch.randint(
            low=0,
            high=len(timesteps),
            size=(1,),
            generator=t_rng,
            device=timesteps.device,
        ).item()
        t = timesteps[idx]

        if t.device != device:
            t = t.to(device)

        # ---- 构造 x_t（prompt-only 时用随机 x0 即可）----
        B_all = len(prompts_all)                      # B + 1 (target)
        x0 = torch.randn((B_all, latent_channels, H, W), generator=g, device=device, dtype=dtype)
        noise = torch.randn(x0.shape,device=x0.device,dtype=x0.dtype,generator=g)

        x_t = pipe.scheduler.add_noise(x0, noise, t)  # [B+1,4,H,W]

        # ---- 单步 UNet + hook（保图）----
        _, acts = pipe.run_with_cache_grad_one_step(
            prompt=prompts_all,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        x_all = acts["output"][args.hook_name]        # [B+1, sample, d_in]
        sample_size = x_all.shape[1]

        x = x_all[:-1].to(device=sae.device, dtype=sae.dtype)                                # [B, sample, d_in]
        x_tgt = x_all[-1:].to(device=sae.device, dtype=sae.dtype)                             # [1, sample, d_in]

        # ---- target prototype（no_grad）----
        with torch.no_grad():
            proto = build_target_proto_from_buffer(sae, x_tgt, k=sae.cfg.k)  # [1, L]

        # ---- SAE encode_sparse（不 no_grad：保留梯度到 x）----
        z = sae.encode_sparse(x)                       # [B*sample, L]
        z_norm = F.normalize(z, dim=-1)
        sim = z_norm @ proto.T                         # [B*sample, 1]

        m = mask.repeat_interleave(sample_size, dim=0).unsqueeze(1)   # [B*sample,1]
        sim_pos = (sim * m).sum() / (m.sum() + 1e-8)                  # erase mean similarity
        loss_erase = sim_pos                                          # 你原来就是压低相似度：minimize(sim_pos)

        # ---- preserve：用 orig unet 单步 no_grad 对齐（同样只跑一个 timestep）----
        loss_pres = torch.tensor(0.0, device=device)
        preserve_idx = torch.where(mask < 0.5)[0]

        if preserve_idx.numel() > 0 and args.lambda_preserve > 0:
            with torch.no_grad():
                saved = pipe.pipe.unet
                pipe.pipe.unet = unet_orig

                _, acts_o = pipe.run_with_cache_grad_one_step(
                    prompt=prompts_all,
                    positions_to_cache=[args.hook_name],
                    timestep=t,
                    latents=x_t,                         # 共享同一个 x_t，最稳定
                    guidance_scale=args.guidance_scale,
                    unconditional=False,
                )
                pipe.pipe.unet = saved

                x_all_o = acts_o["output"][args.hook_name]             # [B+1,sample,d_in]
                x_o = x_all_o[:-1].to(device=sae.device, dtype=sae.dtype)

            # preserve_idx 是 batch 维度索引；x 是 [B,sample,d_in]
            loss_pres = F.mse_loss(x[preserve_idx], x_o[preserve_idx])

        loss = args.lambda_erase * loss_erase + args.lambda_preserve * loss_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        pbar.set_postfix({
            "loss": float(loss.detach().cpu()),
            "erase": float(loss_erase.detach().cpu()),
            "pres": float(loss_pres.detach().cpu()),
        })

        if (step + 1) % args.save_every == 0:
            torch.save(pipe.unet.state_dict(), os.path.join(save_dir, f"unet_step_{step+1}.pth"))
            with open(os.path.join(save_dir, "args.json"), "w") as f:
                json.dump(vars(args), f, indent=2)

if __name__ == "__main__":
    main()

'''
CUDA_VISIBLE_DEVICES=1 python scripts/fine_tune_unet.py \
    --sae_dir /data/jiangman/SAeUron/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_nudity_nudity_0.0_0.0/step-00100000 \
    --target_concept nudity \
    --hook_name unet.up_blocks.1.attentions.1 \
    --lambda_erase 1.0 \
    --lambda_preserve 0.0 
'''