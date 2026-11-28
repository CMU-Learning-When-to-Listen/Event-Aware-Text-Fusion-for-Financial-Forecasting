"""Render aggregate learning curves from the adjacent public metrics.json."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
metrics = json.loads((root / 'metrics.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for clock, color, label in [('decision', '#0072B2', 'DEC: includes origin bar'),
                             ('embargo', '#D55E00', 'EMB: excludes origin bar')]:
    rows = metrics['learning_curves'][clock]
    epoch = [r['epoch'] for r in rows]
    selected = metrics['training'][clock]['selected_epoch']
    for axis, field in zip(axes, ['train_normalized_smooth_l1', 'select_mean_mae_bp']):
        values = [r[field] for r in rows]
        axis.plot(epoch, values, color=color, label=label, linewidth=1.7)
        index = epoch.index(selected)
        axis.scatter([selected], [values[index]], color=color, marker='o', s=40, zorder=5)
        axis.set_xlabel('Completed fit epoch')
        axis.grid(alpha=.2)
axes[0].set(title='Fit objective', ylabel='Normalized mean SmoothL1')
axes[1].set(title='Checkpoint selection', ylabel='Select mean six-horizon MAE (bp)')
axes[1].legend(fontsize=8, loc='upper right')
fig.suptitle('Matched calendar clocks · one seed · former-training development folds', fontsize=11)
fig.savefig(root / 'learning-curves.png', dpi=180)
