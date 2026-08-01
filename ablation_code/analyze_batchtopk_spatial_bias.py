"""
Analyze spatial allocation of active latents for a BatchTopK SAE.

This reproduces the appendix-style diagnostics:
1. distribution of active latents per image sample;
2. average number of active latents per spatial patch.

Example:
python scripts/analyze_batchtopk_spatial_bias.py \
  --sae_path /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/unet.up_blocks.1.attentions.1 \
  --dataset_path /data/jiangman/PEAK/activations/laion-coco-aesthetic/stable-diffusion-v1-4/output/unet.up_blocks.1.attentions.1/csv/coco_1000 \
  --save_dir /data/jiangman/PEAK/analysis/batchtopk_spatial_bias/coco_1000 \
  --batch_size 32 \
  --max_samples 50000
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from SAE.sae import Sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure BatchTopK active-latent allocation across images and patches."
    )
    parser.add_argument("--sae_path", required=True, help="Directory containing cfg.json and sae.safetensors.")
    parser.add_argument("--dataset_path", required=True, help="HuggingFace dataset saved by Dataset.save_to_disk.")
    parser.add_argument("--save_dir", required=True, help="Directory for plots and stats.")
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cuda or cpu.")
    parser.add_argument("--batch_size", type=int, default=32, help="Number of image samples per BatchTopK pool.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on dataset rows.")
    parser.add_argument("--shuffle_seed", type=int, default=None, help="Shuffle dataset rows before batching.")
    parser.add_argument("--k", type=int, default=None, help="Override SAE k. Defaults to cfg.k.")
    parser.add_argument(
        "--grid_size",
        type=int,
        default=None,
        help="Spatial grid width/height. Defaults to sqrt(num_patches), e.g. 16 for 256 patches.",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument(
        "--hist_range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="Only display samples in this histogram x-range, e.g. 5000 11000.",
    )
    parser.add_argument(
        "--hist_xmargin",
        type=float,
        default=0.0,
        help="Extra x-axis margin added around --hist_range.",
    )
    parser.add_argument(
        "--plot_format",
        choices=["png", "pdf"],
        default="png",
        help="Output figure format.",
    )
    parser.add_argument(
        "--no_text",
        action="store_true",
        help="Remove English titles, labels, and stat text while keeping numeric ticks.",
    )
    parser.add_argument(
        "--hist_ygrid",
        action="store_true",
        help="Draw horizontal grid lines at histogram y-axis ticks.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI for saved plots.")
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


@torch.no_grad()
def batchtopk_patch_counts(sae: Sae, acts: torch.Tensor, k: int) -> torch.Tensor:
    """Return selected latent counts per image and patch, shape [B, M]."""
    batch_size, sample_size, d_in = acts.shape
    if d_in != sae.d_in:
        raise ValueError(f"Activation width {d_in} does not match SAE d_in {sae.d_in}.")

    flat, _, _ = sae.preprocess_input(acts)
    pre = sae.pre_acts(flat)

    total_k = batch_size * sample_size * k
    total_k = min(total_k, pre.numel())
    selected = torch.zeros(pre.numel(), dtype=torch.bool, device=pre.device)
    top_indices = pre.flatten().topk(total_k, sorted=False).indices
    selected[top_indices] = True

    return selected.reshape(batch_size, sample_size, sae.num_latents).sum(dim=-1).cpu()


def plot_histogram(
    active_per_sample: np.ndarray,
    save_path: Path,
    hist_range: tuple[float, float] | None = None,
    hist_xmargin: float = 0.0,
    no_text: bool = False,
    hist_ygrid: bool = False,
    dpi: int = 300,
) -> dict[str, int]:
    shown = active_per_sample
    hist_kwargs = {}
    if hist_range is not None:
        low, high = hist_range
        shown = active_per_sample[(active_per_sample >= low) & (active_per_sample <= high)]
        hist_kwargs["range"] = (low, high)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.hist(shown, bins=60, color="#e6a928", edgecolor="black", linewidth=0.8, **hist_kwargs)
    if hist_range is not None:
        low, high = hist_range
        ax.set_xlim(low - hist_xmargin, high + hist_xmargin)
    ax.set_yscale("log")
    if hist_ygrid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", which="major", color="0.85", linewidth=0.8)
    if not no_text:
        ax.set_title("Distribution of active latents per sample")
        ax.set_xlabel("Number of active latents")
        ax.set_ylabel("Frequency")
        stats_text = (
            f"Mean: {active_per_sample.mean():.0f}\n"
            f"Median: {np.median(active_per_sample):.0f}\n"
            f"Max: {active_per_sample.max():.0f}\n"
            f"Min: {active_per_sample.min():.0f}"
        )
        ax.text(
            0.98,
            0.95,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "lightgray", "alpha": 0.9},
        )
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    return {
        "shown_samples": int(shown.shape[0]),
        "hidden_samples": int(active_per_sample.shape[0] - shown.shape[0]),
    }


def plot_heatmap(
    avg_patch_counts: np.ndarray,
    save_path: Path,
    no_text: bool = False,
    dpi: int = 300,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(avg_patch_counts, cmap="viridis", interpolation="nearest")
    if not no_text:
        ax.set_title("Avg. Number of Active Latents per Patch")
        ax.set_xlabel("Patch Width")
        ax.set_ylabel("Patch Height")
    cbar = fig.colorbar(im, ax=ax)
    if not no_text:
        cbar.set_label("Avg. Number of Active Latents")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dtype = resolve_dtype(args.dtype)
    sae = Sae.load_from_disk(args.sae_path, device=args.device, decoder=True).eval()
    sae = sae.to(dtype=dtype)
    k = args.k or sae.cfg.k

    ds = Dataset.load_from_disk(args.dataset_path, keep_in_memory=False)
    if args.shuffle_seed is not None:
        ds = ds.shuffle(seed=args.shuffle_seed)
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds.set_format(type="torch", columns=["activations"], dtype=dtype)

    first_shape = ds[0]["activations"].shape
    sample_size = int(first_shape[-2])
    grid_size = args.grid_size or int(math.isqrt(sample_size))
    if grid_size * grid_size != sample_size:
        raise ValueError(
            f"Cannot infer square grid from {sample_size} patches; pass --grid_size explicitly."
        )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=args.num_workers,
    )

    active_per_sample: list[np.ndarray] = []
    patch_sum = torch.zeros(sample_size, dtype=torch.float64)
    num_samples = 0

    for batch in tqdm(loader, desc="Analyzing BatchTopK allocation"):
        acts = batch["activations"].to(device=args.device, dtype=dtype)
        counts = batchtopk_patch_counts(sae, acts, k=k)
        active_per_sample.append(counts.sum(dim=1).numpy())
        patch_sum += counts.sum(dim=0, dtype=torch.float64)
        num_samples += counts.shape[0]

    active = np.concatenate(active_per_sample)
    avg_patch = (patch_sum / num_samples).numpy().reshape(grid_size, grid_size)

    hist_range = tuple(args.hist_range) if args.hist_range is not None else None
    hist_display = plot_histogram(
        active,
        save_dir / f"active_latents_per_sample.{args.plot_format}",
        hist_range=hist_range,
        hist_xmargin=args.hist_xmargin,
        no_text=args.no_text,
        hist_ygrid=args.hist_ygrid,
        dpi=args.dpi,
    )
    plot_heatmap(
        avg_patch,
        save_dir / f"active_latents_per_patch.{args.plot_format}",
        no_text=args.no_text,
        dpi=args.dpi,
    )
    np.save(save_dir / "active_latents_per_sample.npy", active)
    np.save(save_dir / "avg_active_latents_per_patch.npy", avg_patch)

    stats = {
        "sae_path": str(args.sae_path),
        "dataset_path": str(args.dataset_path),
        "num_samples": int(num_samples),
        "batch_size": int(args.batch_size),
        "shuffle_seed": args.shuffle_seed,
        "sample_size": int(sample_size),
        "grid_size": int(grid_size),
        "k": int(k),
        "expected_mean_active_per_sample": int(sample_size * k),
        "mean_active_per_sample": float(active.mean()),
        "median_active_per_sample": float(np.median(active)),
        "min_active_per_sample": int(active.min()),
        "max_active_per_sample": int(active.max()),
        "hist_range": args.hist_range,
        "hist_xmargin": float(args.hist_xmargin),
        "plot_format": args.plot_format,
        "dpi": int(args.dpi),
        **hist_display,
        "mean_active_per_patch": float(avg_patch.mean()),
        "min_avg_active_per_patch": float(avg_patch.min()),
        "max_avg_active_per_patch": float(avg_patch.max()),
    }
    with open(save_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))
    print(f"Saved plots and stats to {save_dir}")


if __name__ == "__main__":
    main()
