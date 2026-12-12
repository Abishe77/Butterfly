
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path("results/neural")
FIGURES_DIR = Path("results/figures/sensor_count")

SENSOR_COUNTS = [20, 50, 100, 200, 500]
METHODS = ["neural", "gappy_pod"]

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

with (RESULTS_DIR / "sensor_count_seed_aggregate.json").open() as file:
    data = json.load(file)

#overall observed RMSE vs unobserved RMSE

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, region, title in [
    (axes[0], "overall", "Overall-field reconstruction"),
    (axes[1], "unobserved", "Unobserved-region reconstruction"),
]:
    for method in METHODS:
        means = [
            data[str(count)][method][region]["mean"]
            for count in SENSOR_COUNTS
        ]
        stds = [
            data[str(count)][method][region]["std"]
            for count in SENSOR_COUNTS
        ]

        label = "Neural" if method == "neural" else "Gappy POD"

        ax.errorbar(
            SENSOR_COUNTS,
            means,
            yerr=stds,
            marker="o",
            capsize=4,
            linewidth=2,
            label=label,
        )

    ax.set_title(title)
    ax.set_xlabel("Number of sensors")
    ax.set_ylabel("RMSE")
    ax.set_xticks(SENSOR_COUNTS)
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Reconstruction performance vs sensor count")
fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "sensor_count_rmse.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    FIGURES_DIR / "sensor_count_rmse.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# fig 2 neural improvement over gappy pod

fig, ax = plt.subplots(figsize=(8, 5))

means = [
    data[str(count)]["neural_improvement_over_pod_percent"]["mean"]
    for count in SENSOR_COUNTS
]

stds = [
    data[str(count)]["neural_improvement_over_pod_percent"]["std"]
    for count in SENSOR_COUNTS
]

ax.errorbar(
    SENSOR_COUNTS,
    means,
    yerr=stds,
    marker="o",
    capsize=5,
    linewidth=2,
)

ax.axhline(0, linestyle="--", linewidth=1)
ax.set_title("Neural improvement over Gappy POD")
ax.set_xlabel("Number of sensors")
ax.set_ylabel("Unobserved RMSE improvement (%)")
ax.set_xticks(SENSOR_COUNTS)
ax.grid(True, alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "neural_improvement.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    FIGURES_DIR / "neural_improvement.pdf",
    bbox_inches="tight",
)

plt.close(fig)


#fig 3 heatmap across improvments

seeds = sorted(
    data[str(SENSOR_COUNTS[0])]
    ["neural_improvement_over_pod_percent"]["per_seed"].keys(),
    key=int,
)

heatmap = np.array([
    [
        data[str(count)]
        ["neural_improvement_over_pod_percent"]
        ["per_seed"][seed]
        for count in SENSOR_COUNTS
    ]
    for seed in seeds
])

fig, ax = plt.subplots(figsize=(9, 5))

image = ax.imshow(heatmap, aspect="auto")

ax.set_title("Neural improvement across sensor placements")
ax.set_xlabel("Number of sensors")
ax.set_ylabel("Sensor placement seed")

ax.set_xticks(range(len(SENSOR_COUNTS)))
ax.set_xticklabels(SENSOR_COUNTS)

ax.set_yticks(range(len(seeds)))
ax.set_yticklabels(seeds)

for row in range(len(seeds)):
    for col in range(len(SENSOR_COUNTS)):
        ax.text(
            col,
            row,
            f"{heatmap[row, col]:.2f}%",
            ha="center",
            va="center",
        )

fig.colorbar(image, ax=ax, label="Improvement (%)")
fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "seed_improvement_heatmap.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    FIGURES_DIR / "seed_improvement_heatmap.pdf",
    bbox_inches="tight",
)

plt.close(fig)

print(f"Figures saved to: {FIGURES_DIR}")
print("Generated:")
for path in sorted(FIGURES_DIR.iterdir()):
    print(f"  {path.name}")

