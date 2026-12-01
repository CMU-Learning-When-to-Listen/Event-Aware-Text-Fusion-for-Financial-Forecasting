"""Plot aggregate development results; requires only the accompanying metrics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p = Path(__file__).parent
m = json.loads((p / "metrics.json").read_text())
names = ["TrainMedian", "PriceMetadata", "raw-content-v1-Full", "raw-content-v1-Delta", "model-default-v2-Full", "model-default-v2-Delta"]
labels = ["Train median", "Price + metadata", "Raw Full", "Raw Delta", "Default Full", "Default Delta"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
values = [m["metrics"][n]["mean_mae_bp"] for n in names]
axes[0].barh(labels[::-1], values[::-1], color=["#7765a6", "#7765a6", "#489b95", "#489b95", "#98a7b4", "#98a7b4"])
axes[0].set_xlabel("Mean weighted MAE, 20/30 min (bp); lower is better")
axes[0].set_xlim(0, 22)
for i, v in enumerate(values[::-1]):
    axes[0].text(v + .15, i, f"{v:.3f}", va="center", fontsize=9)
comparisons = [
    ("Default Delta vs PriceMetadata", "model-default-v2-Delta_vs_PriceMetadata"),
    ("Default Full vs PriceMetadata", "model-default-v2-Full_vs_PriceMetadata"),
    ("Default Full vs Raw Full", "model-default-v2-Full_vs_raw-content-v1-Full"),
]
for i, (label, key) in enumerate(comparisons[::-1]):
    v = m["paired_gain"][key]["10"]
    lo, hi = v["ci95_bp"]
    axes[1].plot([lo, hi], [i, i], color="#446a80", lw=2)
    axes[1].scatter([v["gain_bp"]], [i], color="#233e51", zorder=3)
axes[1].axvline(0, color="#888", lw=1, ls="--")
axes[1].set_yticks(range(3), [x[0] for x in comparisons[::-1]])
axes[1].set_xlabel("Paired gain in MAE (bp); positive favors candidate")
fig.suptitle("Qwen framing: reused development, not an independent test", fontsize=13)
fig.savefig(p / "figure.png", dpi=180)
