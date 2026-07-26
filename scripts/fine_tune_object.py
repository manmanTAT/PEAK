"""Fine-tune UNet to erase SAE features for objects or artistic styles.

Object mode uses the 80 ``imagenet_templates``. Style mode uses exactly the
30 ``painting_templates`` filled with ``--target_concept``.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.template import imagenet_templates, painting_templates
from utils.utils import seed_everything

from fine_tune_final import (
    clip_truncate_77,
    compute_feature_preserve_loss,
    compute_feature_zero_loss,
    parse_int_list,
    prepare_prompt_embeds_pair,
    rollout_to_t_idx,
    sae_encode_sparse_3d,
    sample_from_pool,
    set_trainable_unet_params,
    target_feature_stats,
    train,
)


# Visible version marker: this file supports both object and style erasure.
STYLE_ERASURE_SUPPORT = True


def load_feature_idxs(raw):
    raw = str(raw).strip()
    if raw.endswith(".json"):
        data = json.loads(Path(raw).read_text(encoding="utf-8"))
        if "feature_idxs" in data:
            return [int(x) for x in data["feature_idxs"]]
        obj = next(iter(data["objects"].values()))
        return [int(x) for x in obj["feature_idxs"]]
    return parse_int_list(raw)

"""
CUDA_VISIBLE_DEVICES=7 /home/jiangman/miniconda3/envs/PEAK/bin/python scripts/fine_tune_object.py \
  --sae_dir /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000 \
  --hook_name unet.up_blocks.1.attentions.2 \
  --erase_type style \
  --target_concept "Van Gogh" \
  --save_dir /data/jiangman/style/VanGogh/2e-5/0/0.1_19/ckpt \
  --lr_unet 2e-5 \
  --lambda_feature_preserve 0 \
  --lambda_irrelevant_preserve 0.1 \
  --erase_steps 100 \
  --rollout_steps 19 \
  --feature_idxs 1193,358,981,1063,1199,385,701,774,370,353,807,826,156,763,42,1205,825,781,383
#   -- 1193,358,1199,370,385,1063,774,825,781,383 \
"""
OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]
STYLE_CLASSES = ["Van Gogh", "Picasso", "Monet", "Paul Gauguin", "Caravaggio"]

def parse_object_list(raw):
    if not raw:
        return list(OBJECT_CLASSES)
    return [name.strip() for name in raw.split(",") if name.strip()]


def load_object_prompts(object_names, tokenizer):
    if len(imagenet_templates) != 80:
        raise ValueError(f"Expected 80 imagenet templates, got {len(imagenet_templates)}")

    prompts_by_object = {}
    all_prompts = []
    for object_name in object_names:
        object_prompts = [
            clip_truncate_77(tokenizer, template.format(object_name))
            for template in imagenet_templates
        ]
        object_prompts = [prompt for prompt in object_prompts if prompt.strip()]
        if not object_prompts:
            raise ValueError(f"No prompts built for object={object_name!r}")
        prompts_by_object[object_name] = object_prompts
        all_prompts.extend(object_prompts)

    return all_prompts, prompts_by_object


def load_style_prompts(target_style, tokenizer):
    """Build exactly 30 target-style prompts from PEAK's painting templates."""
    if len(painting_templates) != 30:
        raise ValueError(
            f"Expected 30 painting templates, got {len(painting_templates)}"
        )

    style_prompts = [
        clip_truncate_77(tokenizer, template.format(target_style))
        for template in painting_templates
    ]
    style_prompts = [prompt for prompt in style_prompts if prompt.strip()]
    if len(style_prompts) != 30:
        raise ValueError(
            f"Expected 30 non-empty style prompts, got {len(style_prompts)} "
            f"for target_style={target_style!r}"
        )
    return style_prompts, {target_style: style_prompts}


def compute_irrelevant_preserve_loss(z_cur, z_ref):
    return (z_cur.float() - z_ref.float()).pow(2).mean()


def train_with_irrelevant_preservation(
    pipe, pipe_ref, sae, args, positive_prompts, irrelevant_prompts, device, dtype
):
    """Train locally so fine_tune_final.py remains unchanged."""
    if not irrelevant_prompts or args.lambda_irrelevant_preserve <= 0:
        raise ValueError("Irrelevant preservation needs prompts and a positive weight")

    save_dir = Path(args.save_dir)
    params = set_trainable_unet_params(pipe.unet, args.unet_train_method)
    opt = torch.optim.AdamW(params, lr=args.lr_unet, eps=args.eps)
    feature_idxs = torch.tensor(
        parse_int_list(args.feature_idxs), device=device, dtype=torch.long
    )
    rng = random.Random(args.seed)
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    pipe_ref.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps_all = pipe.scheduler.timesteps
    rollout_t_idx_pool = list(
        range(1, min(args.rollout_steps, len(timesteps_all) - 2) + 1)
    )
    if not rollout_t_idx_pool:
        raise ValueError("--rollout_steps must be >= 1")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    log_path = save_dir / "train_log.jsonl"
    pbar = tqdm(range(args.erase_steps), desc="finetune UNet")
    for step in pbar:
        t_idx = rng.choice(rollout_t_idx_pool)
        t = timesteps_all[t_idx]

        pos_prompts = sample_from_pool(positive_prompts, args.batch_size, rng)
        pos_embeds, pos_neg_embeds = prepare_prompt_embeds_pair(
            pipe_ref, pos_prompts, args.guidance_scale, device
        )
        x_t_pos = rollout_to_t_idx(
            pipe_ref=pipe_ref,
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=pos_neg_embeds,
            guidance_scale=args.guidance_scale,
            t_idx=t_idx,
            timesteps_all=timesteps_all,
            latent_channels=pipe.unet.config.in_channels,
            height=pipe.unet.config.sample_size,
            width=pipe.unet.config.sample_size,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        with torch.no_grad():
            _, pos_ref_cache = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=pos_embeds,
                negative_prompt_embeds=pos_neg_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t_pos,
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            z_pos_ref = sae_encode_sparse_3d(
                sae, pos_ref_cache["output"][args.hook_name].detach()
            )
        _, pos_cur_cache = pipe.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=pos_embeds,
            negative_prompt_embeds=pos_neg_embeds,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t_pos,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        z_pos_cur = sae_encode_sparse_3d(
            sae, pos_cur_cache["output"][args.hook_name]
        )
        erase_loss = compute_feature_zero_loss(z_pos_cur, feature_idxs)
        target_pres_loss = compute_feature_preserve_loss(
            z_pos_cur, z_pos_ref, feature_idxs
        )
        target_loss = erase_loss + args.lambda_feature_preserve * target_pres_loss

        opt.zero_grad(set_to_none=True)
        target_loss.backward()
        with torch.no_grad():
            _, pos_abs, pos_nonzero = target_feature_stats(z_pos_ref, feature_idxs)
            _, cur_abs, cur_nonzero = target_feature_stats(
                z_pos_cur.detach(), feature_idxs
            )
        del pos_ref_cache, pos_cur_cache, z_pos_ref, z_pos_cur, x_t_pos

        ir_prompts = sample_from_pool(irrelevant_prompts, args.batch_size, rng)
        ir_embeds, ir_neg_embeds = prepare_prompt_embeds_pair(
            pipe_ref, ir_prompts, args.guidance_scale, device
        )
        x_t_ir = rollout_to_t_idx(
            pipe_ref=pipe_ref,
            prompt_embeds=ir_embeds,
            negative_prompt_embeds=ir_neg_embeds,
            guidance_scale=args.guidance_scale,
            t_idx=t_idx,
            timesteps_all=timesteps_all,
            latent_channels=pipe.unet.config.in_channels,
            height=pipe.unet.config.sample_size,
            width=pipe.unet.config.sample_size,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        with torch.no_grad():
            _, ir_ref_cache = pipe_ref.run_with_cache_grad_one_step(
                prompt=None,
                prompt_embeds=ir_embeds,
                negative_prompt_embeds=ir_neg_embeds,
                positions_to_cache=[args.hook_name],
                timestep=t,
                latents=x_t_ir,
                guidance_scale=args.guidance_scale,
                unconditional=False,
            )
            z_ir_ref = sae_encode_sparse_3d(
                sae, ir_ref_cache["output"][args.hook_name].detach()
            )
        _, ir_cur_cache = pipe.run_with_cache_grad_one_step(
            prompt=None,
            prompt_embeds=ir_embeds,
            negative_prompt_embeds=ir_neg_embeds,
            positions_to_cache=[args.hook_name],
            timestep=t,
            latents=x_t_ir,
            guidance_scale=args.guidance_scale,
            unconditional=False,
        )
        z_ir_cur = sae_encode_sparse_3d(
            sae, ir_cur_cache["output"][args.hook_name]
        )
        irrelevant_pres_loss = compute_irrelevant_preserve_loss(z_ir_cur, z_ir_ref)
        weighted_ir_loss = args.lambda_irrelevant_preserve * irrelevant_pres_loss
        weighted_ir_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=args.max_grad_norm)
        opt.step()

        total_loss = target_loss.detach() + weighted_ir_loss.detach()
        row = {
            "step": int(step),
            "timestep_idx": int(t_idx),
            "scheduler_timestep": int(t.item()),
            "erase_loss_raw": float(erase_loss.detach().cpu()),
            "pres_loss_raw": float(target_pres_loss.detach().cpu()),
            "irrelevant_pres_loss_raw": float(irrelevant_pres_loss.detach().cpu()),
            "total_loss": float(total_loss.cpu()),
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "lambda_irrelevant_preserve": float(args.lambda_irrelevant_preserve),
            "rollout_steps": int(args.rollout_steps),
            "target_pos_ref_abs_mean": float(pos_abs.cpu()),
            "target_pos_ref_nonzero": float(pos_nonzero.cpu()),
            "target_cur_abs_mean": float(cur_abs.cpu()),
            "target_cur_nonzero": float(cur_nonzero.cpu()),
            "feature_idxs": feature_idxs.detach().cpu().tolist(),
            "positive_prompt_example": pos_prompts[0],
            "irrelevant_prompt_example": ir_prompts[0],
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (step + 1) % args.save_every == 0:
            torch.save(
                pipe.unet.state_dict(),
                save_dir / f"unet_step_{step + 1:06d}.pt",
            )
        pbar.set_postfix(
            erase=float(erase_loss.detach().cpu()),
            pres=float(target_pres_loss.detach().cpu()),
            ir_pres=float(irrelevant_pres_loss.detach().cpu()),
        )

    final_path = save_dir / "final.pt"
    torch.save(pipe.unet.state_dict(), final_path)
    print(f"[done] saved final UNet ckpt: {final_path}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Fine-tune UNet to erase object or style SAE features."
    )
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument("--sae_dir",type=str,default=("/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125"))
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument(
        "--erase_type",
        type=str,
        default="object",
        choices=["object", "style"],
        help="object: 80 ImageNet templates; style: 30 painting templates.",
    )
    ap.add_argument(
        "--target_concept",
        type=str,
        default="",
        help="Target style for --erase_type style; overrides --target_object.",
    )
    ap.add_argument("--target_object", type=str, default="Snoopy")
    ap.add_argument("--train_objects",type=str,default="Snoopy",help="Comma-separated object names for training prompts (80 templates each).")
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/instance/Snoopy/2e-5/ckpt")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--unet_train_method",type=str,default="esd-x",choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"])
    ap.add_argument("--lr_unet", type=float, default=2e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feature_idxs",type=str,default="1027,798,145,10,380,1022,1018,857,29,615",help="Comma-separated ids or JSON path from select_object_features.py")
    ap.add_argument("--lambda_feature_preserve", type=float, default=1)
    ap.add_argument(
        "--lambda_irrelevant_preserve",
        type=float,
        default=0.0,
        help="Preserve all SAE features on irrelevant prompts; zero uses original training.",
    )
    ap.add_argument(
        "--irrelevant_concepts",
        type=str,
        default="",
        help="Comma-separated preserve concepts; defaults to non-target benchmark classes.",
    )
    ap.add_argument("--rollout_steps", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.erase_type == "style" and not args.target_concept:
        raise ValueError("--target_concept is required when --erase_type style")
    args.target_concept = args.target_concept or args.target_object
    if args.erase_type == "style":
        # Keep legacy fields meaningful in args.json and downstream scripts.
        args.target_object = args.target_concept
        args.train_objects = args.target_concept
    args.feature_idxs = ",".join(str(x) for x in load_feature_idxs(args.feature_idxs))

    seed_everything(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name, torch_dtype=dtype, safety_checker=None
    ).to(device)
    pipe.vae.to("cpu")
    pipe.set_progress_bar_config(disable=True)

    pipe_ref = HookedStableDiffusionPipeline.from_pretrained(
        args.model_name, torch_dtype=dtype, safety_checker=None
    ).to(device)
    pipe_ref.vae.to("cpu")
    pipe_ref.set_progress_bar_config(disable=True)
    pipe_ref.unet.eval()
    for param in pipe_ref.unet.parameters():
        param.requires_grad_(False)

    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()
        pipe_ref.unet.enable_xformers_memory_efficient_attention()

    sae = Sae.load_from_disk(os.path.join(args.sae_dir, args.hook_name), device=device, decoder=True)
    sae = sae.eval().to(dtype=dtype)
    for param in sae.parameters():
        param.requires_grad_(False)

    if args.erase_type == "style":
        train_concepts = [args.target_concept]
        positive_prompts, prompts_by_concept = load_style_prompts(
            args.target_concept, pipe.tokenizer
        )
        templates = painting_templates
        default_irrelevant_concepts = [
            name for name in STYLE_CLASSES if name != args.target_concept
        ]
    else:
        train_concepts = parse_object_list(args.train_objects)
        positive_prompts, prompts_by_concept = load_object_prompts(
            train_concepts, pipe.tokenizer
        )
        templates = imagenet_templates
        default_irrelevant_concepts = [
            name for name in OBJECT_CLASSES if name not in train_concepts
        ]

    irrelevant_concepts = (
        parse_object_list(args.irrelevant_concepts)
        if args.irrelevant_concepts
        else default_irrelevant_concepts
    )
    irrelevant_prompts = []
    irrelevant_prompts_by_concept = {}
    if args.lambda_irrelevant_preserve > 0:
        for concept in irrelevant_concepts:
            if args.erase_type == "style":
                concept_prompts, _ = load_style_prompts(concept, pipe.tokenizer)
            else:
                concept_prompts, _ = load_object_prompts([concept], pipe.tokenizer)
            irrelevant_prompts_by_concept[concept] = concept_prompts
            irrelevant_prompts.extend(concept_prompts)

    print(
        f"[data] training prompts: {len(positive_prompts)} "
        f"({len(train_concepts)} {args.erase_type} target(s) x "
        f"{len(templates)} templates)"
    )

    prompt_payload = {
        "erase_type": args.erase_type,
        "target_concept": args.target_concept,
        "target_object": args.target_object,
        "train_concepts": train_concepts,
        "train_objects": train_concepts if args.erase_type == "object" else [],
        "template_source": (
            "painting_templates"
            if args.erase_type == "style"
            else "imagenet_templates"
        ),
        "template_count": len(templates),
        "prompt_count": len(positive_prompts),
        "prompts_by_concept": prompts_by_concept,
        "prompts_by_object": (
            prompts_by_concept if args.erase_type == "object" else {}
        ),
        "prompts_by_style": (
            prompts_by_concept if args.erase_type == "style" else {}
        ),
        "prompts": positive_prompts,
        "irrelevant_concepts": irrelevant_concepts,
        "irrelevant_prompt_count": len(irrelevant_prompts),
        "irrelevant_prompts_by_concept": irrelevant_prompts_by_concept,
        "feature_idxs": [int(x) for x in args.feature_idxs.split(",")],
    }
    with open(save_dir / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(prompt_payload, f, ensure_ascii=False, indent=2)

    train_kwargs = {
        "pipe": pipe,
        "pipe_ref": pipe_ref,
        "sae": sae,
        "args": args,
        "positive_prompts": positive_prompts,
        "device": device,
        "dtype": dtype,
    }
    if args.lambda_irrelevant_preserve > 0:
        train_with_irrelevant_preservation(
            **train_kwargs, irrelevant_prompts=irrelevant_prompts
        )
    else:
        train(**train_kwargs)


if __name__ == "__main__":
    main()
