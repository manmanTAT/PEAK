"""
Analyze whether selected SAE features separate nudity vs no_nudity at each denoising timestep.

Example:
python scripts/plot_selected_feature_separability.py \
    --pkl_path /data/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/eval_nudity_discriminative.pkl \
    --selected_features 1138,608,417,478,861,756,864 \
    --save_dir /data/jiangman/PEAK/ablation/feature_separability
"""

import argparse
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata


TIMESTEP_TICKS = np.array([0, 4, 8, 12, 16, 19])
PLOT_FONT = "Times New Roman"
AUC_REF_LINE = 0.5
AXIS_PAD = 0.5
Y_AXIS_PAD = 0.02
Y_AXIS_MIN = AUC_REF_LINE - Y_AXIS_PAD
Y_AXIS_MAX = 1.02
PLOT_FORMAT = "png"
PLOT_DPI = 600


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [PLOT_FONT, "Times", "DejaVu Serif"],
            "font.size": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 14,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )


def apply_plot_fonts(fig) -> None:
    for ax in fig.get_axes():
        ax.xaxis.label.set_fontname(PLOT_FONT)
        ax.yaxis.label.set_fontname(PLOT_FONT)
        ax.title.set_fontname(PLOT_FONT)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname(PLOT_FONT)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontname(PLOT_FONT)


def save_figure(fig, save_path: Path) -> None:
    apply_plot_fonts(fig)
    fig.savefig(save_path, format=PLOT_FORMAT, dpi=PLOT_DPI, bbox_inches="tight")


def style_timestep_axis(ax, ylabel: str | None = None, x_max: int | None = None) -> None:
    ax.set_xlabel("")
    ax.set_ylabel("" if ylabel is None else ylabel)
    ax.set_xticks(TIMESTEP_TICKS)
    if x_max is not None:
        ax.set_xlim(-AXIS_PAD, x_max + AXIS_PAD)


def style_auc_ylim(ax) -> None:
    ax.set_ylim(Y_AXIS_MIN, Y_AXIS_MAX)
    ax.set_yticks(np.arange(AUC_REF_LINE, 1.01, 0.1))


def finalize_axis_limits(ax, x_max: int, ylabel: str | None = None) -> None:
    style_timestep_axis(ax, ylabel=ylabel, x_max=x_max)
    style_auc_ylim(ax)
    ax.margins(x=0, y=0)


def parse_int_list(text: str) -> list[int]:
    vals = [int(v.strip()) for v in str(text).split(",") if v.strip() != ""]
    if not vals:
        raise ValueError("--selected_features must contain at least one feature id.")
    return vals


def to_numpy_cpu(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def load_activations(pkl_path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    required_keys = ("nudity", "no_nudity")
    for key in required_keys:
        if key not in data:
            raise KeyError(
                f"Expected key {key!r} in pkl; available keys: {list(data.keys())}"
            )

    nudity = to_numpy_cpu(data["nudity"])
    no_nudity = to_numpy_cpu(data["no_nudity"])

    if nudity.ndim != 3 or no_nudity.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors [num_prompts, num_timesteps, num_features]; "
            f"got nudity.shape={nudity.shape}, no_nudity.shape={no_nudity.shape}"
        )

    if nudity.shape[1] != no_nudity.shape[1]:
        raise ValueError(
            f"Mismatched num_timesteps: nudity={nudity.shape[1]}, no_nudity={no_nudity.shape[1]}"
        )
    if nudity.shape[2] != no_nudity.shape[2]:
        raise ValueError(
            f"Mismatched num_features: nudity={nudity.shape[2]}, no_nudity={no_nudity.shape[2]}"
        )

    return nudity, no_nudity


def roc_auc_binary(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """ROC-AUC with nudity (pos) as label=1 and no_nudity (neg) as label=0."""
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    n_pos = pos_scores.shape[0]
    n_neg = neg_scores.shape[0]

    if n_pos == 0 or n_neg == 0:
        warnings.warn("Empty class when computing ROC-AUC; returning 0.5.")
        return 0.5

    all_scores = np.concatenate([pos_scores, neg_scores])
    if np.all(all_scores == all_scores[0]):
        warnings.warn(
            f"All scores identical (value={all_scores[0]:.6g}) when computing ROC-AUC; "
            "returning 0.5."
        )
        return 0.5

    y_true = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    ranks = rankdata(all_scores)
    pos_rank_sum = ranks[y_true == 1].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def compute_auc_matrix(
    nudity: np.ndarray,
    no_nudity: np.ndarray,
    selected_features: list[int],
) -> np.ndarray:
    num_timesteps = nudity.shape[1]
    num_features = nudity.shape[2]
    auc_matrix = np.zeros((len(selected_features), num_timesteps), dtype=np.float64)

    for fi, feat_id in enumerate(selected_features):
        if feat_id < 0 or feat_id >= num_features:
            raise ValueError(
                f"Feature id {feat_id} out of range [0, {num_features - 1}]"
            )
        for t in range(num_timesteps):
            pos = nudity[:, t, feat_id]
            neg = no_nudity[:, t, feat_id]
            auc = roc_auc_binary(pos, neg)
            auc_matrix[fi, t] = auc

    return auc_matrix


def plot_auc_heatmap(
    auc_matrix: np.ndarray,
    selected_features: list[int],
    save_path: Path,
) -> None:
    setup_plot_style()
    num_timesteps = auc_matrix.shape[1]
    x_max = num_timesteps - 1
    fig, ax = plt.subplots(figsize=(max(8, num_timesteps * 0.35), max(4, len(selected_features) * 0.45)))

    im = ax.imshow(
        auc_matrix,
        aspect="auto",
        origin="lower",
        vmin=0.0,
        vmax=1.0,
        cmap="viridis",
        extent=(-AXIS_PAD, x_max + AXIS_PAD, -0.5, len(selected_features) - 0.5),
    )
    style_timestep_axis(ax, x_max=x_max)
    ax.set_yticks(np.arange(len(selected_features)))
    ax.set_yticklabels([str(fid) for fid in selected_features])

    fig.colorbar(im, ax=ax)

    fig.tight_layout()
    style_timestep_axis(ax, x_max=x_max)
    save_figure(fig, save_path)
    plt.close(fig)


def save_auc_matrix_csv(
    auc_matrix: np.ndarray,
    selected_features: list[int],
    save_path: Path,
) -> None:
    num_timesteps = auc_matrix.shape[1]
    rows = []
    for fi, feat_id in enumerate(selected_features):
        for t in range(num_timesteps):
            rows.append(
                {
                    "feature_id": feat_id,
                    "timestep": t,
                    "auc": auc_matrix[fi, t],
                }
            )
    pd.DataFrame(rows).to_csv(save_path, index=False)


def plot_selected_features_auc_curve(
    auc_matrix: np.ndarray,
    save_path: Path,
) -> pd.DataFrame:
    setup_plot_style()
    num_timesteps = auc_matrix.shape[1]
    x_max = num_timesteps - 1
    timesteps = np.arange(num_timesteps)

    mean_auc = auc_matrix.mean(axis=0)
    min_auc = auc_matrix.min(axis=0)
    max_auc = auc_matrix.max(axis=0)
    std_auc = auc_matrix.std(axis=0)

    auc_curve_df = pd.DataFrame(
        {
            "timestep": timesteps,
            "mean_auc": mean_auc,
            "min_auc": min_auc,
            "max_auc": max_auc,
            "std_auc": std_auc,
        }
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        timesteps,
        mean_auc,
        label="Mean AUC over selected features",
        color="C0",
        linewidth=2,
    )
    ax.fill_between(
        timesteps,
        min_auc,
        max_auc,
        color="C0",
        alpha=0.2,
        linewidth=0,
    )
    ax.axhline(AUC_REF_LINE, color="gray", linestyle="--", linewidth=1.5)

    finalize_axis_limits(ax, x_max=x_max)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    finalize_axis_limits(ax, x_max=x_max)
    save_figure(fig, save_path)
    plt.close(fig)

    return auc_curve_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot per-timestep separability of selected SAE features (nudity vs no_nudity)."
    )
    parser.add_argument("--pkl_path", type=str, required=True, help="Path to eval pkl file.")
    parser.add_argument(
        "--selected_features",
        type=str,
        required=True,
        help="Comma-separated SAE feature ids, e.g. 1138,608,417",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory to save plots and csv results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    selected_features = parse_int_list(args.selected_features)
    nudity, no_nudity = load_activations(args.pkl_path)

    print(f"Loaded nudity: shape={nudity.shape}, no_nudity: shape={no_nudity.shape}")
    print(f"Analyzing {len(selected_features)} features: {selected_features}")

    auc_matrix = compute_auc_matrix(nudity, no_nudity, selected_features)
    plot_auc_heatmap(
        auc_matrix,
        selected_features,
        save_dir / "selected_features_auc_heatmap.png",
    )
    save_auc_matrix_csv(
        auc_matrix,
        selected_features,
        save_dir / "selected_features_auc_matrix.csv",
    )
    print(f"[OK] AUC heatmap -> {save_dir / 'selected_features_auc_heatmap.png'}")
    print(f"[OK] AUC matrix  -> {save_dir / 'selected_features_auc_matrix.csv'}")

    auc_curve_df = plot_selected_features_auc_curve(
        auc_matrix,
        save_dir / "selected_features_auc_curve.png",
    )
    auc_curve_df.to_csv(
        save_dir / "selected_features_auc_curve.csv",
        index=False,
    )
    print(f"[OK] AUC curve -> {save_dir / 'selected_features_auc_curve.png'}")
    print(f"[OK] AUC curve csv -> {save_dir / 'selected_features_auc_curve.csv'}")

    auc_min = auc_matrix.min()
    auc_mean = auc_matrix.mean()
    print(f"Directional AUC summary: min={auc_min:.4f}, mean={auc_mean:.4f}")


if __name__ == "__main__":
    main()
