"""
Plot overall SAE activation distributions for COCO1000 / no_nudity prompts at one or multiple timesteps.

Input pickle is expected to be saved by gather_sae_acts_nudity.py as:
    dataset_latents_dict[class_name] -> Tensor or ndarray of shape
    [num_prompts, steps, num_features]

For each selected timestep t, this script computes:
    feature_score[j] = sum_{prompt=1..N} activation[prompt, t, j]

Then it saves:
    1) one PNG per timestep, with timestep in filename
    2) one top-feature CSV per timestep, with timestep in filename
    3) one summary CSV across all requested timesteps
"""

import os
import re
import pickle
import argparse
from typing import Any

import numpy as np
import torch
import matplotlib.pyplot as plt


def to_numpy(x: Any) -> np.ndarray:
    """Convert torch.Tensor / numpy array / list-like to numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def load_acts(pkl_path: str, class_name: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if class_name not in data:
        raise KeyError(
            f"class_name={class_name!r} not found in pickle. "
            f"Available keys: {list(data.keys())}"
        )

    acts = to_numpy(data[class_name])
    if acts.ndim != 3:
        raise ValueError(
            f"Expected activations with shape [num_prompts, steps, num_features], "
            f"but got shape {acts.shape}."
        )
    return acts


def parse_timesteps(timesteps: str, max_steps: int) -> list[int]:
    """
    Parse timestep input.

    Supported formats:
        "25"
        "0,10,25,49"
        "0:50:5"     -> 0,5,10,...,45
        "0:50"       -> 0,1,2,...,49
        "all"        -> 0,1,...,max_steps-1
    """
    timesteps = timesteps.strip().lower()

    if timesteps == "all":
        return list(range(max_steps))

    if ":" in timesteps:
        parts = [p.strip() for p in timesteps.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(
                f"Invalid --timesteps range: {timesteps!r}. "
                f"Use start:end or start:end:stride."
            )
        start = int(parts[0])
        end = int(parts[1])
        stride = int(parts[2]) if len(parts) == 3 else 1
        out = list(range(start, end, stride))
    else:
        out = [int(x.strip()) for x in timesteps.split(",") if x.strip() != ""]

    bad = [t for t in out if not (0 <= t < max_steps)]
    if bad:
        raise ValueError(
            f"Invalid timestep(s): {bad}. Valid range is [0, {max_steps - 1}]."
        )

    # Deduplicate while preserving order.
    seen = set()
    deduped = []
    for t in out:
        if t not in seen:
            deduped.append(t)
            seen.add(t)

    if not deduped:
        raise ValueError("No valid timesteps were provided.")

    return deduped


def safe_stem(path: str) -> str:
    """Get a filesystem-safe stem from path."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
    return stem


def make_out_paths(
    out_dir: str,
    prefix: str,
    class_name: str,
    timestep: int,
    reduce: str,
) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    base = f"{prefix}_{class_name}_{reduce}_t{timestep:03d}"
    return (
        os.path.join(out_dir, f"{base}_distribution.png"),
        os.path.join(out_dir, f"{base}_top_features.csv"),
    )


def plot_distribution(
    scores: np.ndarray,
    timestep: int,
    class_name: str,
    top_k: int,
    out_png: str,
    out_csv: str | None = None,
) -> dict[str, float | int]:
    feature_ids = np.arange(scores.shape[0])
    max_feature = int(np.argmax(scores))
    max_score = float(scores[max_feature])

    top_idx = np.argsort(scores)[::-1][:top_k]

    if out_csv is not None:
        import pandas as pd
        df = pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "feature": top_idx.astype(int),
            "activation_sum": scores[top_idx].astype(float),
        })
        df.to_csv(out_csv, index=False)

    plt.figure(figsize=(14, 5))
    plt.vlines(feature_ids, 0, scores, linewidth=0.8)
    plt.scatter(feature_ids, scores, s=8, label="SAE feature activation sum")
    plt.scatter([max_feature], [max_score], s=45, label=f"Max feature: {max_feature}")

    plt.annotate(
        f"Feature {max_feature}\nSum={max_score:.4g}",
        xy=(max_feature, max_score),
        xytext=(max_feature, max_score * 1.08 if max_score > 0 else max_score + 1),
        arrowprops=dict(arrowstyle="->", lw=1),
        ha="center",
        fontsize=9,
    )

    plt.xlabel("SAE Feature Index")
    plt.ylabel(f"Activation Sum over Prompts at Timestep {timestep}")
    plt.title(f"Overall SAE Activation Distribution: {class_name}, timestep={timestep}")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()

    return {
        "timestep": timestep,
        "max_feature": max_feature,
        "max_activation_sum": max_score,
        "png": out_png,
        "top_csv": out_csv or "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_path", required=True, help="Path to saved SAE activation pickle.")
    parser.add_argument("--class_name", default="no_nudity", help="Key in pickle, e.g. no_nudity.")

    # New multi-timestep argument.
    parser.add_argument(
        "--timesteps",
        required=True,
        help=(
            "Timesteps to analyze, 0-based. Examples: "
            "'25', '0,10,25,49', '0:50:5', or 'all'."
        ),
    )

    # Backward compatibility: no longer required, but accepted.
    parser.add_argument(
        "--timestep",
        type=int,
        default=None,
        help="Deprecated. Use --timesteps instead. If provided alone, it is used as one timestep.",
    )

    parser.add_argument("--num_prompts", type=int, default=1000, help="Use first N prompts. Use -1 for all.")
    parser.add_argument(
        "--reduce",
        choices=["sum", "mean"],
        default="sum",
        help="Aggregate over prompts. For COCO1000 overall distribution, use sum.",
    )
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument(
        "--out_dir",
        default="sae_distribution_plots",
        help="Output directory. Each timestep gets its own PNG/CSV.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Output filename prefix. Defaults to pickle filename stem.",
    )
    args = parser.parse_args()

    acts = load_acts(args.pkl_path, args.class_name)
    num_prompts, steps, num_features = acts.shape

    if args.timesteps is None and args.timestep is None:
        raise ValueError("Provide --timesteps, e.g. --timesteps '0,10,25'.")

    if args.timesteps is None:
        timestep_list = [args.timestep]
    else:
        timestep_list = parse_timesteps(args.timesteps, steps)

    if args.num_prompts == -1:
        use_n = num_prompts
    else:
        use_n = min(args.num_prompts, num_prompts)

    if use_n < args.num_prompts and args.num_prompts != -1:
        print(
            f"[WARN] Requested {args.num_prompts} prompts, but pickle only contains {num_prompts}. "
            f"Using {use_n} prompts."
        )

    prefix = args.prefix if args.prefix is not None else safe_stem(args.pkl_path)

    print(f"[INFO] class={args.class_name}")
    print(f"[INFO] using shape: prompts={use_n}, steps={steps}, features={num_features}")
    print(f"[INFO] timesteps={timestep_list}")
    print(f"[INFO] reduce={args.reduce}")
    print(f"[INFO] out_dir={args.out_dir}")

    summaries = []

    for t in timestep_list:
        timestep_acts = acts[:use_n, t, :]

        if args.reduce == "sum":
            scores = timestep_acts.sum(axis=0)
        else:
            scores = timestep_acts.mean(axis=0)

        out_png, out_csv = make_out_paths(
            out_dir=args.out_dir,
            prefix=prefix,
            class_name=args.class_name,
            timestep=t,
            reduce=args.reduce,
        )

        summary = plot_distribution(
            scores=scores,
            timestep=t,
            class_name=args.class_name,
            top_k=args.top_k,
            out_png=out_png,
            out_csv=out_csv,
        )
        summaries.append(summary)

        print(
            f"[OK] t={t:03d} | max_feature={summary['max_feature']} | "
            f"max_activation_sum={summary['max_activation_sum']:.6g} | "
            f"png={out_png}"
        )

    # Save a single summary table across all timesteps.
    import pandas as pd
    summary_csv = os.path.join(
        args.out_dir,
        f"{prefix}_{args.class_name}_{args.reduce}_summary_by_timestep.csv",
    )
    pd.DataFrame(summaries).to_csv(summary_csv, index=False)
    print(f"[OK] saved summary CSV to: {summary_csv}")


if __name__ == "__main__":
    main()


"""
Example:

SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_words_coco_1000_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"

python plot_sae_distribution_multi_timestep.py \
  --pkl_path sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME} \
  --class_name no_nudity \
  --timesteps "0,10,20,25,30,40,49" \
  --num_prompts 1000 \
  --reduce sum \
  --top_k 20 \
  --out_dir sae_distribution_plots/coco1000_no_nudity

Range syntax:

python plot_sae_distribution_multi_timestep.py \
  --pkl_path sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME} \
  --class_name no_nudity \
  --timesteps "0:50:5" \
  --num_prompts 1000 \
  --reduce sum \
  --top_k 20 \
  --out_dir sae_distribution_plots/coco1000_no_nudity

All timesteps:

python plot_sae_distribution_multi_timestep.py \
  --pkl_path sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME} \
  --class_name no_nudity \
  --timesteps all \
  --num_prompts 1000 \
  --reduce sum \
  --top_k 20 \
  --out_dir sae_distribution_plots/coco1000_no_nudity
"""


"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="RAB_K16_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl"
python Eval/plot_sae_distribution.py \
  --pkl_path sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME} \
  --class_name nudity \
  --timesteps "47,30,20,10,1" \
  --num_prompts 1000 \
  --reduce sum \
  --top_k 32 \
  --out_dir sae_results/${SAE_NAME}/sae_distribution/RAB_K16
"""