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
from utils.template import imagenet_templates
from utils.utils import seed_everything

# Reuse training utilities from fine_tune_final.py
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


def load_feature_idxs(raw):
    raw = str(raw).strip()
    if raw.endswith(".json"):
        data = json.loads(Path(raw).read_text(encoding="utf-8"))
        if "feature_idxs" in data:
            return [int(x) for x in data["feature_idxs"]]
        obj = next(iter(data["objects"].values()))
        return [int(x) for x in obj["feature_idxs"]]
    return parse_int_list(raw)


OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]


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


def parse_args():
    ap = argparse.ArgumentParser(description="Fine-tune UNet to erase object SAE features.")
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/stable-diffusion-v1-4")
    ap.add_argument(
        "--sae_dir",
        type=str,
        default=(
            "/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/"
            "batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000"
        ),
    )
    ap.add_argument("--hook_name", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--target_object", type=str, default="Snoopy")
    ap.add_argument(
        "--train_objects",
        type=str,
        default="Snoopy",
        help="Comma-separated object names for training prompts (80 templates each).",
    )
    ap.add_argument("--save_dir", type=str, default="/data/jiangman/instance/Snoopy/ckpt")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument(
        "--unet_train_method",
        type=str,
        default="esd-x",
        choices=["esd-u", "esd-x", "esd-x-strict", "esd-all"],
    )
    ap.add_argument("--lr_unet", type=float, default=3e-5)
    ap.add_argument("--eps", type=float, default=6.25e-10)
    ap.add_argument("--erase_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument(
        "--feature_idxs",
        type=str,
        default="results/object_features/Snoopy.json",
        help="Comma-separated ids or JSON path from select_object_features.py",
    )
    ap.add_argument("--lambda_feature_preserve", type=float, default=0.05)
    ap.add_argument("--rollout_steps", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    args.target_concept = args.target_object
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

    train_objects = parse_object_list(args.train_objects)
    positive_prompts, prompts_by_object = load_object_prompts(train_objects, pipe.tokenizer)
    print(
        f"[data] training prompts: {len(positive_prompts)} "
        f"({len(train_objects)} objects x {len(imagenet_templates)} templates)"
    )

    prompt_payload = {
        "target_object": args.target_object,
        "train_objects": train_objects,
        "template_count": len(imagenet_templates),
        "prompt_count": len(positive_prompts),
        "prompts_by_object": prompts_by_object,
        "prompts": positive_prompts,
        "feature_idxs": [int(x) for x in args.feature_idxs.split(",")],
    }
    with open(save_dir / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(prompt_payload, f, ensure_ascii=False, indent=2)

    train(
        pipe=pipe,
        pipe_ref=pipe_ref,
        sae=sae,
        args=args,
        positive_prompts=positive_prompts,
        device=device,
        dtype=dtype,
    )


if __name__ == "__main__":
    main()
