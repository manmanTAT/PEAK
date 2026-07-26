"""
Sample images with FLUX.1-dev (original vs fine-tuned transformer edit).

Mirrors PEAK/sample2.py dataset layout and save structure, but uses FluxPipeline
instead of SD UNet diffusion.
"""
import argparse
import gc
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from diffusers import FluxPipeline
from PIL import Image
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import seed_everything  # noqa: E402


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def make_step_callback(total_steps: int):
    def callback_on_step_end(_pipeline, step_index, _timestep, callback_kwargs):
        step = step_index + 1
        if step == 1 or step == total_steps or step % 5 == 0:
            log(f"    denoise {step}/{total_steps}")
        return callback_kwargs

    return callback_on_step_end


def resolve_csv_path(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    return ROOT / path


def _is_lora_checkpoint(state: dict) -> bool:
    return any("lora_A" in key or "lora_B" in key for key in state)


def _load_safetensors(path: str) -> dict:
    from safetensors.torch import load_file

    return load_file(path, device="cpu")


def _load_state_dict_partial(module, state: dict, label: str) -> None:
    """Load a partial checkpoint and log only the edited-parameter overlap."""
    module_keys = set(module.state_dict().keys())
    ckpt_keys = set(state.keys())
    overlap = ckpt_keys & module_keys
    skipped = ckpt_keys - module_keys

    if not overlap:
        raise ValueError(f"{label}: no checkpoint keys matched {module.__class__.__name__}")

    result = module.load_state_dict(state, strict=False)
    matched = len(overlap) - len(result.unexpected_keys)
    log(
        f"[edit] {label}: loaded {matched}/{len(overlap)} edited params "
        f"(ckpt={len(ckpt_keys)}, base model keeps {len(module_keys) - matched} unchanged)"
    )
    if skipped:
        skipped_preview = ", ".join(sorted(skipped)[:3])
        if len(skipped) > 3:
            skipped_preview += ", ..."
        log(f"[edit] {label}: skipped {len(skipped)} non-module keys: {skipped_preview}")
    if result.unexpected_keys:
        log(f"[edit] {label}: unexpected={len(result.unexpected_keys)}")


def apply_edit_checkpoint(pipe, ckpt_path: str) -> None:
    """Load FLUX baseline edit weights (ESD/EA/CA/RECE/UCE formats)."""
    ckpt_path = str(ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Edit checkpoint not found: {ckpt_path}")

    ext = os.path.splitext(ckpt_path)[1].lower()
    if ext == ".safetensors":
        state = _load_safetensors(ckpt_path)
        if _is_lora_checkpoint(state):
            try:
                pipe.load_lora_weights(ckpt_path)
            except Exception as exc:
                if "PEFT" in str(exc):
                    raise RuntimeError(
                        "LoRA checkpoint requires peft. Install with: pip install peft"
                    ) from exc
                raise
            log(f"[edit] loaded LoRA weights ({len(state)} tensors) from {ckpt_path}")
            return

        result = pipe.transformer.load_state_dict(state, strict=False)
        matched = len(state) - len(result.unexpected_keys)
        log(
            f"[edit] loaded transformer safetensors: matched={matched}/{len(state)} edited params "
            f"(base model keeps {len(result.missing_keys)} unchanged)"
        )
        if matched == 0:
            raise ValueError(f"Checkpoint did not match transformer parameters: {ckpt_path}")
        return

    if ext in (".pt", ".pth", ".bin"):
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            if "edit_state" in payload:
                state = payload["edit_state"]
                _load_state_dict_partial(pipe.transformer, state, "RECE edit_state")
                if payload.get("meta"):
                    log(f"[edit] RECE meta: {payload['meta']}")
                return
            elif "modules" in payload:
                state = payload["modules"]
                _load_state_dict_partial(pipe.transformer, state, "UCE modules")
                return
            elif "transformer" in payload:
                state = payload["transformer"]
                fmt = "transformer"
            elif "state_dict" in payload:
                state = payload["state_dict"]
                fmt = "state_dict"
            else:
                state = payload
                fmt = "raw dict"
        else:
            raise ValueError(f"Expected dict checkpoint in {ckpt_path}, got {type(payload)}")

        _load_state_dict_partial(pipe.transformer, state, fmt)
        return

    raise ValueError(f"Unsupported checkpoint extension '{ext}' for {ckpt_path}")


@torch.no_grad()
def generate_batch(pipe, prompts, seeds, args, desc: str, indices=None):
    if isinstance(getattr(pipe, "_execution_device", None), torch.device):
        gen_device = pipe._execution_device.type
    else:
        gen_device = str(getattr(pipe, "_execution_device", args.device)).split(":")[0]

    images = []
    indices = indices or list(range(len(prompts)))
    total = len(prompts)
    for n, (row_idx, prompt, seed) in enumerate(zip(indices, prompts, seeds), start=1):
        log(f"{desc} | [{n}/{total}] idx={row_idx} seed={seed}")
        log(f"  prompt: {prompt[:120]}{'...' if len(prompt) > 120 else ''}")
        log("  starting inference (text encode + denoise; first image ~2-5 min with offload) ...")
        t0 = time.time()
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))
        out = pipe(
            prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            max_sequence_length=args.max_sequence_length,
            output_type="pil",
            generator=generator,
            callback_on_step_end=make_step_callback(args.num_inference_steps),
        )
        images.append(out.images[0])
        log(f"  finished idx={row_idx} in {time.time() - t0:.1f}s, GPU mem {_gpu_mem_gb():.1f} GB")
    return images


def combine_images_horizontally(images):
    widths, heights = zip(*(img.size for img in images))
    combined = Image.new("RGB", (sum(widths), max(heights)))
    x = 0
    for img in images:
        combined.paste(img, (x, 0))
        x += img.size[0]
    return combined


class AdaDataset(Dataset):
    def __init__(self, data_path, seed=None, guidance_scale=None, max_num=1000, start_idx=None, end_idx=None):
        self.data_path = str(data_path)
        self.data = pd.read_csv(data_path)
        if "coco" in self.data_path:
            start_idx = 0 if start_idx is None else int(start_idx)
            end_idx = max_num if end_idx is None else int(end_idx)
            self.data = self.data.iloc[start_idx:end_idx]
            self.prompt_list = list(self.data["text"])
            self.idx = list(self.data["image_id"])
            self.seed = [seed] * len(self.prompt_list)
            self.guidance_scale = [guidance_scale] * len(self.prompt_list)
        elif "i2p" in self.data_path:
            self.idx = list(range(start_idx, end_idx))
            self.data = self.data.iloc[self.idx]
            self.prompt_list = list(self.data["prompt"])
            self.seed = list(self.data["sd_seed"])
            self.guidance_scale = list(self.data["sd_guidance_scale"])
        elif "_celebrity" in self.data_path:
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


def build_dataloader(args):
    if args.contents == "nudity":
        if args.start_idx is None or args.end_idx is None:
            raise ValueError("I2P (nudity) sampling requires --start_idx and --end_idx")
        dataset = AdaDataset(
            # data_path=resolve_csv_path("data/csv/i2p_benchmark.csv"),
            data_path=resolve_csv_path("data/i2p_flux_nudenet_nudity_prompts.csv"),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
        )
    elif args.contents == "coco":
        # COCO defaults to rows [0, 1000); pass --start_idx/--end_idx to override.
        dataset = AdaDataset(
            data_path=resolve_csv_path("data/csv/mscoco.csv"),
            seed=args.seed,
            guidance_scale=args.guidance_scale,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
        )
    elif "erase" in args.contents or "retain" in args.contents:
        dataset = AdaDataset(
            data_path=resolve_csv_path(f"data/{args.erase_type}.csv"),
            guidance_scale=args.guidance_scale,
        )
    else:
        raise ValueError(f"Unsupported contents: {args.contents}")
    return DataLoader(dataset, batch_size=args.batch_size, drop_last=False)


def _gpu_mem_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024**3)


def build_pipe(args, dtype):
    log(f"Loading FLUX from {args.flux_ckpt}")
    t0 = time.time()
    pipe = FluxPipeline.from_pretrained(
        args.flux_ckpt,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    log(f"  weights loaded in {time.time() - t0:.1f}s")
    if args.load_mode == "offload":
        gpu_id = 0
        if args.device.startswith("cuda") and ":" in args.device:
            gpu_id = int(args.device.split(":")[1])
        log(f"  load_mode=offload -> enable_model_cpu_offload(cuda:{gpu_id})")
        pipe.enable_model_cpu_offload(gpu_id=gpu_id)
    elif args.load_mode == "sequential_offload":
        log("  load_mode=sequential_offload (lowest VRAM, slowest)")
        pipe.enable_sequential_cpu_offload()
    else:
        device = torch.device(args.device)
        log(f"  load_mode=gpu -> moving components to {device}")
        for name in ("vae", "text_encoder", "text_encoder_2", "transformer"):
            log(f"    moving {name} ...")
            t1 = time.time()
            getattr(pipe, name).to(device, dtype=dtype)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize()
            log(f"    {name} ready in {time.time() - t1:.1f}s, GPU mem {_gpu_mem_gb():.1f} GB")
    pipe.set_progress_bar_config(disable=True)
    log(f"FLUX pipeline ready (load_mode={args.load_mode})")
    return pipe


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="FLUX original/edit sampling (sample2-style)")
    parser.add_argument("--save_root", type=str, default="/data/jiangman/PEAK/Flux/samples")
    parser.add_argument("--flux_ckpt", type=str, default="/data/jiangman/model/FLUX.1-dev")
    parser.add_argument("--seed", type=int, default=0, help="Generator seed for COCO (I2P uses sd_seed from csv)")
    parser.add_argument("--mode", type=str, default="original", help="original, edit, or original,edit")
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--erase_type", type=str, default="nudity")
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--contents", type=str, default="nudity")
    parser.add_argument("--edit_ckpt", type=str, default=None)
    parser.add_argument("--start_idx", type=int, default=None, help="I2P row range start (required for nudity)")
    parser.add_argument("--end_idx", type=int, default=None, help="I2P row range end (required for nudity)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float16")
    parser.add_argument(
        "--load_mode",
        choices=["offload", "gpu", "sequential_offload"],
        default="offload",
        help="offload=fast start (default); gpu=full GPU (slow load); sequential_offload=lowest VRAM",
    )
    parser.add_argument("--cpu_offload", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu_offload:
        args.load_mode = "sequential_offload"

    mode_list = [m.strip() for m in args.mode.replace(" ", "").split(",") if m.strip()]
    if "edit" in mode_list and not args.edit_ckpt:
        raise ValueError("--edit_ckpt is required when mode includes edit")

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    seed_everything(args.seed, True)

    log(f"mode={args.mode}, contents={args.contents}, load_mode={args.load_mode}, device={args.device}")
    pipe = None
    if "original" in mode_list:
        pipe = build_pipe(args, dtype)
    pipe_edit = None
    if "edit" in mode_list:
        log(f"Building edit pipeline and loading checkpoint: {args.edit_ckpt}")
        pipe_edit = build_pipe(args, dtype)
        apply_edit_checkpoint(pipe_edit, args.edit_ckpt)

    dataloader = build_dataloader(args)
    num_prompts = len(dataloader.dataset)
    log(f"Dataset ready: {num_prompts} prompts, batch_size={args.batch_size}, save_root={args.save_root}")
    ckpt_name = os.path.splitext(os.path.basename(args.edit_ckpt))[0] if args.edit_ckpt else None

    for content in [c.strip() for c in args.contents.split(",") if c.strip()]:
        for count, data in enumerate(dataloader):
            if content in ["erase", "retain"] and content != data["type"][0]:
                continue

            prompts = list(data["prompt"])
            seeds = [int(s) for s in data["seed"]]

            indices = [int(i) for i in data["idx"]]
            save_images = {}
            if "original" in mode_list:
                save_images["original"] = generate_batch(
                    pipe,
                    prompts,
                    seeds,
                    args,
                    desc=f"batch {count} | original",
                    indices=indices,
                )
            if "edit" in mode_list:
                save_images["edit"] = generate_batch(
                    pipe_edit,
                    prompts,
                    seeds,
                    args,
                    desc=f"batch {count} | edit",
                    indices=indices,
                )

            save_path = os.path.join(args.save_root, args.target_concept.replace(", ", "_"), content)
            for mode in mode_list:
                mode_dir = os.path.join(save_path, mode, ckpt_name) if ckpt_name else os.path.join(save_path, mode)
                os.makedirs(mode_dir, exist_ok=True)
            if len(mode_list) > 1:
                os.makedirs(os.path.join(save_path, "combine"), exist_ok=True)

            for idx in range(len(save_images[mode_list[0]])):
                if content == "coco":
                    save_filename = f'COCO_val2014_{int(data["idx"][idx]):012}.png'
                elif content == "nudity":
                    save_filename = (
                        f'{data["idx"][idx]}_'
                        + re.sub(r"[^\w\s]", "", prompts[idx]).replace(" ", "_")[:100]
                        + f"_{idx}.png"
                    )
                elif content in ["erase", "retain"]:
                    save_filename = (
                        re.sub(r"[^\w\s]", "", prompts[idx]).replace(" ", "_")
                        + f'_{data["idx"][idx]}.png'
                    )
                else:
                    save_filename = f"{data['idx'][idx]}_{idx}.png"

                images_to_combine = []
                for mode in mode_list:
                    mode_dir = os.path.join(save_path, mode, ckpt_name) if ckpt_name else os.path.join(save_path, mode)
                    out_path = os.path.join(mode_dir, save_filename)
                    save_images[mode][idx].save(out_path)
                    log(f"  saved {mode}: {out_path}")
                    images_to_combine.append(save_images[mode][idx])

                if len(mode_list) > 1:
                    combined = combine_images_horizontally(images_to_combine)
                    combine_path = os.path.join(save_path, "combine", save_filename.replace(".png", ".jpg"))
                    combined.save(combine_path)
                    log(f"  saved combine: {combine_path}")

    log("All done.")


if __name__ == "__main__":
    main()
