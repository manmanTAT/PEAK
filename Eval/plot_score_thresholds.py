# plot_score_thresholds.py
# 早期很多 feature 都有较高的重要性分数，因此高分位阈值较高；
# 随着去噪进行，只有少数 feature 仍与具体概念高度相关，高分位阈值逐渐下降。
import os
import sys
import pickle
import argparse

import torch
import matplotlib.pyplot as plt


def compute_feature_importance(
    concept_latents_dict,
    target_concept,
    timestep_idx,
    epsilon=1e-8,
):
    if target_concept not in concept_latents_dict:
        raise ValueError(f"target_concept '{target_concept}' not found.")

    target_latents = concept_latents_dict[target_concept][:, timestep_idx, :].float()
    mean_target = target_latents.mean(dim=0)

    other_concepts = [c for c in concept_latents_dict.keys() if c != target_concept]

    if len(other_concepts) == 0:
        return mean_target

    other_latents = torch.cat(
        [
            concept_latents_dict[c][:, timestep_idx, :].float()
            for c in other_concepts
        ],
        dim=0,
    )
    mean_others = other_latents.mean(dim=0)

    p_target = mean_target / (mean_target.sum() + epsilon)
    p_others = mean_others / (mean_others.sum() + epsilon)

    scores = p_target - p_others
    return scores


def percentile_threshold(scores, percentile):
    return torch.quantile(scores.float(), percentile / 100.0).item()


@torch.no_grad()
def compute_threshold_curves(
    concept_latents_dict,
    target_concept,
    percentiles=(99.999, 99.995),
):
    num_steps = concept_latents_dict[target_concept].shape[1]

    curves = {p: [] for p in percentiles}

    for timestep_idx in range(num_steps):
        scores = compute_feature_importance(
            concept_latents_dict=concept_latents_dict,
            target_concept=target_concept,
            timestep_idx=timestep_idx,
        )

        for p in percentiles:
            th = percentile_threshold(scores, p)
            curves[p].append(th)

        print(
            f"timestep={timestep_idx:03d} | "
            + " | ".join([f"p{p}={curves[p][-1]:.6g}" for p in percentiles])
        )

    return curves


def plot_threshold_curves(
    curves,
    save_path,
    reverse_x=True,
):
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 12,
        "axes.labelsize": 17,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    num_steps = len(next(iter(curves.values())))

    x = list(range(num_steps, 0, -1))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    for p, thresholds in curves.items():
        ax.plot(
            x,
            thresholds,
            linewidth=2.3,
            label=f"{p}th Percentile",
        )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Threshold Value")

    x_pad = 1.8
    ax.set_xlim(num_steps + x_pad, 1 - x_pad)

    xticks = [num_steps, 40, 30, 20, 10, 1]
    xticks = [t for t in xticks if 1 <= t <= num_steps]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])

    # y 轴：曲线留空间，刻度也不要贴边
    y_min = min(min(v) for v in curves.values())
    y_max = max(max(v) for v in curves.values())

    y_range = y_max - y_min
    y_pad = 0.15 * y_range

    y_lower = max(0.0, y_min - y_pad)
    y_upper = y_max + y_pad

    ax.set_ylim(y_lower, y_upper)

    # 6 个刻度，但放在坐标轴内部，避免头尾贴边
    yticks = np.linspace(y_lower + 0.08 * (y_upper - y_lower),
                        y_upper - 0.08 * (y_upper - y_lower),
                        6)

    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.3f}" for y in yticks])

    ax.legend(loc="upper right", frameon=True)

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.8,
        alpha=0.45,
    )

    fig.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    print(f"[OK] saved figure to: {save_path}")

    plt.show()

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--latents_path",
        type=str,
        required=True,
        help="Path to concept_latents_dict pkl file.",
    )
    parser.add_argument(
        "--target_concept",
        type=str,
        default="nudity",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="figures/thresholds_across_timesteps.png",
    )
    parser.add_argument(
        "--no_reverse_x",
        action="store_true",
        help="Do not reverse x-axis. Default plots denoising timestep from T to 1.",
    )

    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        concept_latents_dict = pickle.load(f)

    print("Loaded concepts:", list(concept_latents_dict.keys()))
    print("Target shape:", concept_latents_dict[args.target_concept].shape)

    curves = compute_threshold_curves(
        concept_latents_dict=concept_latents_dict,
        target_concept=args.target_concept,
        percentiles=(99.99, 99.95),
    )

    plot_threshold_curves(
        curves=curves,
        save_path=args.save_path,
        reverse_x=not args.no_reverse_x,
    )


if __name__ == "__main__":
    main()

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_words_coco_${HOOK_POINT}.pkl"

CUDA_VISIBLE_DEVICES=1 python Eval/plot_score_thresholds.py \
  --latents_path "sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --save_path "figures/timestep_thresholds_99.99.pdf"
"""
