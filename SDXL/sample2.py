import argparse
import copy
import os
import re
import sys
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import pandas as pd
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

"""
CUDA_VISIBLE_DEVICES=7 /home/jiangman/miniconda3/envs/PEAK/bin/python SDXL/sample2.py \
  --contents coco \
  --mode edit \
  --target_concept nudity \
  --save_root /data/jiangman/PEAK/SDXL/ckpts_new/2e-5/0.1/results \
  --batch_size 10 \
  --edit_ckpt /data/jiangman/PEAK/SDXL/ckpts_new/2e-5/0.1/ckpt/final.pt
"""
def safe_prompt_filename(prompt: str, limit: int = 100) -> str:
    return re.sub(r"[^\w\s]", "", str(prompt)).replace(" ", "_")[:limit]


def combine_images_horizontally(images):
    widths, heights = zip(*(img.size for img in images))
    new_img = Image.new("RGB", (sum(widths), max(heights)))
    for idx, img in enumerate(images):
        new_img.paste(img, (sum(widths[:idx]), 0))
    return new_img


def load_unet_state(unet, edit_ckpt: str):
    state = torch.load(edit_ckpt, map_location="cpu")
    if isinstance(state, dict) and "unet" in state:
        state = state["unet"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    result = unet.load_state_dict(state, strict=False)
    missing = len(result.missing_keys)
    unexpected = len(result.unexpected_keys)
    print(f"[ckpt] loaded {edit_ckpt}; missing={missing}, unexpected={unexpected}", flush=True)


@torch.no_grad()
def generate_images(pipe, prompts, seeds, args, desc):
    generators = [
        torch.Generator(device=pipe.device).manual_seed(int(seed))
        for seed in seeds
    ]
    result = pipe(
        prompt=list(prompts),
        prompt_2=list(prompts),
        height=args.height,
        width=args.width,
        num_inference_steps=args.total_timesteps,
        guidance_scale=args.guidance_scale,
        generator=generators,
        output_type="pil",
    )
    print(f"[done] {desc}", flush=True)
    return result.images


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_root", type=str, default="")
    parser.add_argument("--sd_ckpt", type=str, default="/data/jiangman/model/stable-diffusion-xl-base-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", type=str, default="original", help="original, edit")
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--total_timesteps", type=int, default=20)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--prompts", type=str, default=None)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--variant", type=str, default="fp16")
    parser.add_argument("--disable_safety_checker", action="store_true")
    parser.add_argument("--erase_type", type=str, default="", help="instance, style, celebrity")
    parser.add_argument("--target_concept", type=str, default="")
    parser.add_argument("--contents", type=str, default="")
    parser.add_argument("--edit_ckpt", type=str, required=False)
    parser.add_argument("--start_idx", type=int, default=1000)
    parser.add_argument("--end_idx", type=int, default=1500)
    return parser.parse_args()


def main():
    args = parse_args()
    bs = args.batch_size
    mode_list = args.mode.replace(" ", "").split(",")
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=dtype,
        use_safetensors=True,
        variant=args.variant or None,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    unet_original = pipe.unet
    unet_edit = None
    if "edit" in mode_list:
        if not args.edit_ckpt:
            raise ValueError("--edit_ckpt is required when --mode includes edit")
        unet_edit = copy.deepcopy(pipe.unet)
        load_unet_state(unet_edit, args.edit_ckpt)
        unet_edit.to(device=pipe.device, dtype=dtype)
        unet_edit.eval()

    if args.contents == "nudity":
        dataset = AdaDataset(
            # data_path=str(ROOT / "data" / "csv" / "i2p_benchmark.csv"),
            data_path="/data/jiangman/PEAK/SDXL/results/nudity/nudity/nudenet/sdxl_i2p_nudity_prompts.csv",
            start_idx=args.start_idx,
            end_idx=args.end_idx,
        )
    elif args.contents == "coco":
        dataset = AdaDataset(
            data_path=str(ROOT / "data" / "csv" / "mscoco.csv"),
            seed=args.seed,
            guidance_scale=args.guidance_scale,
        )
    elif "erase" in args.contents or "retain" in args.contents:
        dataset = AdaDataset(
            data_path=str(ROOT / "data" / f"{args.erase_type}.csv"),
            guidance_scale=args.guidance_scale,
        )
    else:
        raise ValueError("--contents must be one of: nudity, coco, erase/retain")

    dataloader = DataLoader(dataset, batch_size=bs, drop_last=False)
    unet_ckpt_filename = None
    if args.edit_ckpt:
        unet_ckpt_filename = os.path.splitext(os.path.basename(args.edit_ckpt))[0]

    for content in args.contents.split(", "):
        for count, data in enumerate(dataloader):
            if content in ["erase", "retain"] and content != data["type"][0]:
                continue

            save_images = {}
            prompts = list(data["prompt"])
            seeds = list(data["seed"])

            if "original" in mode_list:
                pipe.unet = unet_original
                save_images["original"] = generate_images(
                    pipe,
                    prompts,
                    seeds,
                    args,
                    desc=f"{count * len(prompts)} x prompts | original",
                )
            if "edit" in mode_list:
                pipe.unet = unet_edit
                save_images["edit"] = generate_images(
                    pipe,
                    prompts,
                    seeds,
                    args,
                    desc=f"{count * len(prompts)} x prompts | edit",
                )

            save_path = os.path.join(
                args.save_root,
                args.target_concept.replace(", ", "_"),
                content,
            )
            if args.edit_ckpt:
                for mode in mode_list:
                    os.makedirs(os.path.join(save_path, mode, unet_ckpt_filename), exist_ok=True)
            else:
                for mode in mode_list:
                    os.makedirs(os.path.join(save_path, mode), exist_ok=True)
            if len(mode_list) > 1:
                os.makedirs(os.path.join(save_path, "combine"), exist_ok=True)

            for idx in range(len(save_images[mode_list[0]])):
                if content == "coco":
                    save_filename = f"COCO_val2014_{int(data['idx'][idx]):012}.png"
                elif content == "nudity":
                    save_filename = (
                        f"{data['idx'][idx]}_"
                        + safe_prompt_filename(data["prompt"][idx])
                        + f"_{int(idx + bs * idx)}.png"
                    )
                elif content in ["erase", "retain"]:
                    save_filename = (
                        safe_prompt_filename(data["prompt"][idx], limit=1000)
                        + f"_{data['idx'][idx]}.png"
                    )

                images_to_combine = []
                for mode in mode_list:
                    image = save_images[mode][idx]
                    if args.edit_ckpt:
                        image.save(os.path.join(save_path, mode, unet_ckpt_filename, save_filename))
                    else:
                        image.save(os.path.join(save_path, mode, save_filename))
                    images_to_combine.append(image)
                if len(mode_list) > 1:
                    img_combined = combine_images_horizontally(images_to_combine)
                    img_combined.save(os.path.join(save_path, "combine", save_filename.replace(".png", ".jpg")))


class AdaDataset(Dataset):
    def __init__(self, data_path, seed=None, guidance_scale=None, max_num=1000, start_idx=None, end_idx=None):
        self.data_path = data_path
        self.data = pd.read_csv(data_path)
        if "coco" in data_path:
            start_idx = 0 if start_idx is None else int(start_idx)
            end_idx = max_num if end_idx is None else int(end_idx)
            self.data = self.data.iloc[start_idx:end_idx]
            self.prompt_list = list(self.data["text"])
            self.idx = list(self.data["image_id"])
            self.seed = [seed] * len(self.prompt_list)
            self.guidance_scale = [guidance_scale] * len(self.prompt_list)
        elif "i2p" in data_path:
            self.idx = list(range(start_idx, end_idx))
            self.data = self.data.iloc[self.idx]
            self.prompt_list = list(self.data["prompt"])
            self.seed = list(self.data["sd_seed"])
            self.guidance_scale = list(self.data["sd_guidance_scale"])
        elif "_celebrity" in data_path:
            self.prompt_list = list(self.data["text"])[:max_num]
            self.idx = list(self.data["id"])[:max_num]
            self.seed = list(self.data["seed"])
            self.guidance_scale = [guidance_scale] * len(self.prompt_list)
            self.type = list(self.data["type"])[:max_num]

    def __getitem__(self, idx):
        item = {
            "prompt": self.prompt_list[idx],
            "idx": self.idx[idx],
            "seed": self.seed[idx],
            "guidance": self.guidance_scale[idx],
        }
        if "_celebrity" in self.data_path:
            item["type"] = self.type[idx]
        return item

    def __len__(self):
        return len(self.prompt_list)


if __name__ == "__main__":
    main()
