import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


groups = ["Snoopy + Hello Kitty", "Spongebob + Pikachu + Mickey"]
original = [94.8125, 93.9167]
current = [56.2500, 87.0417]

x = np.arange(len(groups))
width = 0.18

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

fig, ax = plt.subplots(figsize=(8.6, 5.6))
bars_original = ax.bar(
    x - width / 2,
    original,
    width,
    label="Original",
    color="#4C78A8",
    edgecolor="white",
    linewidth=0.8,
)
bars_current = ax.bar(
    x + width / 2,
    current,
    width,
    label="Current",
    color="#F58518",
    edgecolor="white",
    linewidth=0.8,
)

ax.set_xticks(x, groups)
ax.set_xlim(-0.45, 1.45)
ax.set_ylim(0, 105)
ax.set_yticks(np.arange(0, 101, 20))
ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper center", ncol=2)

for index, (before, after) in enumerate(zip(original, current)):
    arrow_x = x[index] + width * 1.55
    ax.annotate(
        "",
        xy=(arrow_x, before),
        xytext=(arrow_x, after),
        arrowprops={
            "arrowstyle": "<->",
            "color": "#555555",
            "linewidth": 1.2,
        },
    )
    ax.text(
        arrow_x + 0.035,
        (before + after) / 2,
        f"−{before - after:.2f} pp",
        ha="left",
        va="center",
        color="#444444",
        fontsize=10,
    )

fig.tight_layout()
output_dir = Path(
    "/data/jiangman/PEAK/ckpts/instance/Snoopy_Hello_Kitty/"
    "multiconcept_7feat_mickey_filtered/feature_mse_0.01_irrelevant_0/"
    "results/Snoopy/record_metrics"
)
output_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(output_dir / "grouped_object_acc_original_vs_current.png", dpi=240, bbox_inches="tight")
fig.savefig(output_dir / "grouped_object_acc_original_vs_current.pdf", bbox_inches="tight")
plt.close(fig)
