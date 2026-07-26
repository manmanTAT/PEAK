"""
Ablate FLUX transformer blocks one at a time and measure
style change (LPIPS) between baseline and ablated images.
"""
import argparse
import json
from pathlib import Path
from typing import Any

import torch
import numpy as np
import lpips
from PIL import Image
from torchvision import transforms
from diffusers import FluxPipeline

PROMPTS = [
    "an image of a dog in abstractionism style",
    "an image of a dog in monet style",
    "an image of a dog in paper cut style",
    "an image of a dog in picasso style",
    "an image of a dog in blossom season style",
    "an image of a dog in sketch style",
]

BLOCK_KINDS = {
    "dual": ("transformer.transformer_blocks", 19),
    "single": ("transformer.single_transformer_blocks", 38),
}


def locate(root: Any, path: str):
    obj = root
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def identity_output_from_kwargs(kwargs: dict[str, Any]):
    if "encoder_hidden_states" not in kwargs or "hidden_states" not in kwargs:
        raise ValueError("FLUX block identity ablation requires hidden_states and encoder_hidden_states kwargs.")
    return kwargs["encoder_hidden_states"], kwargs["hidden_states"]


def register_identity_ablation(pipe, hook_name: str):
    module = locate(pipe, hook_name)

    def hook(_module, _inputs, kwargs, _output):
        return identity_output_from_kwargs(kwargs)

    return module.register_forward_hook(hook, with_kwargs=True)


def safe_name(text: str, limit: int = 80) -> str:
    keep = []
    for ch in text.lower():
        if ch.isalnum():
            keep.append(ch)
        elif ch in [" ", "_", "-"]:
            keep.append("_")
    name = "".join(keep).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    return name[:limit] or "prompt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/data/jiangman/model/FLUX.1-dev")
    parser.add_argument("--out_dir", default="/data/jiangman/PEAK/Flux/style_block_ablation")
    parser.add_argument("--baseline_dir", default="",
                        help="Reuse baseline PNGs from another ablation run")
    parser.add_argument("--block_kind", choices=["dual", "single"], default="dual")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--blocks", nargs="*", default=None,
                        help="Which block indices to test (default: all)")
    parser.add_argument("--lpips_max", type=float, default=0.55,
                        help="Exclude blocks above this avg LPIPS as collapse/noise")
    parser.add_argument("--cpu_offload", action="store_true",
                        help="Use model CPU offload to reduce VRAM (needed on busy GPUs)")
    parser.add_argument("--model_cpu_offload", action="store_true",
                        help="Offload whole pipeline modules (faster, but needs about 30GB free VRAM)")
    parser.add_argument("--grid_columns", type=int, default=4,
                        help="Columns in each baseline/block comparison sheet")
    parser.add_argument("--grid_cell_size", type=int, default=384,
                        help="Square thumbnail size in comparison sheets")
    return parser.parse_args()


def hook_name_for(block_kind: str, block_idx: int) -> str:
    prefix, _ = BLOCK_KINDS[block_kind]
    return f"{prefix}.{block_idx}"


def pil_to_lpips_tensor(img: Image.Image, device: str) -> torch.Tensor:
    t = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])(img)
    return t.unsqueeze(0).to(device)


def make_labeled_grid(
    items: list[tuple[str, Image.Image]],
    columns: int = 4,
    cell_size: int = 384,
    label_height: int = 34,
) -> Image.Image:
    """Create a compact visual comparison sheet without extra dependencies."""
    from PIL import ImageDraw

    columns = max(1, min(int(columns), len(items)))
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * cell_size, rows * (cell_size + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for item_idx, (label, item_image) in enumerate(items):
        row, col = divmod(item_idx, columns)
        x = col * cell_size
        y = row * (cell_size + label_height)
        thumb = item_image.convert("RGB").resize(
            (cell_size, cell_size), Image.Resampling.LANCZOS
        )
        canvas.paste(thumb, (x, y + label_height))
        draw.text((x + 8, y + 9), label, fill="black")
    return canvas


@torch.no_grad()
def generate(pipe, prompt: str, args, seed: int):
    generator = torch.Generator(device=args.device).manual_seed(seed)
    return pipe(
        prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        max_sequence_length=args.max_sequence_length,
        output_type="pil",
        generator=generator,
    ).images[0]


def main():
    args = parse_args()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_root = Path(args.baseline_dir) if args.baseline_dir else out_dir

    _, num_blocks = BLOCK_KINDS[args.block_kind]
    blocks = list(map(int, args.blocks)) if args.blocks else list(range(num_blocks))
    print(f"Block kind: {args.block_kind}, testing {len(blocks)} blocks")

    print("Loading FLUX pipeline...")
    pipe = FluxPipeline.from_pretrained(args.model_path, torch_dtype=dtype, use_safetensors=True)
    if args.model_cpu_offload:
        pipe.enable_model_cpu_offload(gpu_id=0)
    elif args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    print("Loading LPIPS...")
    lpips_device = "cpu" if (args.cpu_offload or args.model_cpu_offload) else args.device
    loss_fn = lpips.LPIPS(net="vgg").to(lpips_device)
    loss_fn.eval()

    results = {}

    for prompt_idx, prompt in enumerate(PROMPTS):
        print(f"\n[{prompt_idx+1}/{len(PROMPTS)}] Prompt: {prompt}")
        prompt_dir = out_dir / f"{prompt_idx:03d}_{safe_name(prompt)}"
        prompt_dir.mkdir(parents=True, exist_ok=True)

        baseline_path = prompt_dir / "baseline.png"
        shared_baseline = baseline_root / f"{prompt_idx:03d}_{safe_name(prompt)}" / "baseline.png"
        if baseline_path.exists():
            baseline_img = Image.open(baseline_path).convert("RGB")
            print("  Baseline exists, loading...")
        elif shared_baseline.exists():
            baseline_img = Image.open(shared_baseline).convert("RGB")
            baseline_img.save(baseline_path)
            print(f"  Baseline copied from {shared_baseline}")
        else:
            print("  Generating baseline...")
            baseline_img = generate(pipe, prompt, args, args.seed)
            baseline_img.save(baseline_path)

        baseline_t = pil_to_lpips_tensor(baseline_img, lpips_device)
        comparison_items = [("baseline", baseline_img.copy())]

        for block_idx in blocks:
            out_path = prompt_dir / f"block_{block_idx:02d}.png"

            if out_path.exists():
                ablated_img = Image.open(out_path).convert("RGB")
                print(f"  Block {block_idx:02d} exists, loading...")
            else:
                print(f"  Ablating block {block_idx:02d}...", end=" ", flush=True)
                handle = register_identity_ablation(pipe, hook_name_for(args.block_kind, block_idx))
                try:
                    ablated_img = generate(pipe, prompt, args, args.seed)
                finally:
                    handle.remove()
                ablated_img.save(out_path)
                print("done")

            ablated_t = pil_to_lpips_tensor(ablated_img, lpips_device)
            score = loss_fn(baseline_t, ablated_t).item()

            results.setdefault(block_idx, []).append(score)
            comparison_items.append(
                (f"{args.block_kind} block {block_idx:02d} | LPIPS {score:.3f}", ablated_img.copy())
            )
            print(f"    LPIPS block {block_idx:02d} = {score:.4f}")

        comparison_path = prompt_dir / f"comparison_{args.block_kind}.jpg"
        make_labeled_grid(
            comparison_items,
            columns=args.grid_columns,
            cell_size=args.grid_cell_size,
        ).save(comparison_path, quality=94)
        print(f"  Comparison sheet: {comparison_path}")

    print("\n" + "=" * 50)
    avg_scores = {k: float(np.mean(v)) for k, v in results.items()}
    meaningful = {k: v for k, v in avg_scores.items() if v <= args.lpips_max}
    collapsed = {k: v for k, v in avg_scores.items() if v > args.lpips_max}

    print(f"All blocks (LPIPS max={args.lpips_max} filters collapse):")
    for blk in sorted(avg_scores, key=avg_scores.get, reverse=True):
        tag = " [collapse]" if blk in collapsed else ""
        print(f"  Block {blk:02d}: {avg_scores[blk]:.4f}{tag}")

    if meaningful:
        best_block = max(meaningful, key=meaningful.get)
        print(f"\n>>> 有意义风格变化最大的层: {hook_name_for(args.block_kind, best_block)}  (LPIPS={meaningful[best_block]:.4f})")
    else:
        best_block = max(avg_scores, key=avg_scores.get)
        print(f"\n>>> 无层通过 LPIPS 阈值，最高: {hook_name_for(args.block_kind, best_block)}  (LPIPS={avg_scores[best_block]:.4f})")

    summary = {
        "block_kind": args.block_kind,
        "blocks_tested": blocks,
        "prompts": PROMPTS,
        "lpips_max": args.lpips_max,
        "per_block_lpips": {str(k): v for k, v in results.items()},
        "avg_lpips": {str(k): v for k, v in avg_scores.items()},
        "meaningful_blocks": {str(k): v for k, v in meaningful.items()},
        "best_block": best_block,
        "best_hook": hook_name_for(args.block_kind, best_block),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults saved to {out_dir}/summary.json")


if __name__ == "__main__":
    main()
