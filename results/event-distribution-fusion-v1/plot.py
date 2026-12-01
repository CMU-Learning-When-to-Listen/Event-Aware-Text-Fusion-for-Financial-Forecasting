"""Render aggregate-only training and selection curves."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

p = Path(__file__).parent
event = json.loads((p / "event-selection-aggregates.json").read_text())
foundation = json.loads((p / "foundation-aggregates.json").read_text())
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
colors = {"metadata": "#256f84", "text": "#a34d69"}
for col, mode in enumerate(("joint", "detached")):
    ax = axes[0, col]
    for kind in ("metadata", "text"):
        arm = event["arms"][mode + "-" + kind]
        rows = arm["curve"]
        x = [r["epoch"] for r in rows]
        ax.plot(x, [r["dev_mae_bp"] for r in rows], color=colors[kind], lw=2, label=kind.title() + " select")
        train = [r for r in rows if "train_mae_bp" in r]
        ax.plot([r["epoch"] for r in train], [r["train_mae_bp"] for r in train],
                color=colors[kind], lw=1.5, ls="--", alpha=.8, label=kind.title() + " fit")
        ax.scatter([arm["selected_pass"]], [arm["selected_mae_bp"]],
                   s=56, facecolor="white", edgecolor=colors[kind], linewidth=2, zorder=4)
    ax.set_title(mode.title() + " foundation: event adaptation")
    ax.set_xlabel("Event training pass")
    ax.set_ylabel("Event 20/30-minute weighted MAE (bp)")
    ax.set_xlim(0, 200)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1, col]
    f = foundation["arms"][mode]
    rows = f["curves"]
    x = [r["epoch"] for r in rows]
    ax.plot(x, [r["train"]["median_mae_bp"] for r in rows], color="#486b9a", label="Fit")
    ax.plot(x, [r["select"]["median_mae_bp"] for r in rows], color="#bf7a34", label="Select")
    ax.scatter([f["best_epoch"]], [f["best"]["select"]["median_mae_bp"]],
               s=56, facecolor="white", edgecolor="#bf7a34", linewidth=2, zorder=4)
    ax.set_title(mode.title() + " foundation: six-horizon price fit")
    ax.set_xlabel("Foundation epoch")
    ax.set_ylabel("Mean six-horizon median MAE (bp)")
    ax.set_xlim(1, 60)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.suptitle("Internal fit and selection only • open circles mark selected checkpoints • final 149 pending", fontsize=13)
fig.savefig(p / "figure.png", dpi=180)
