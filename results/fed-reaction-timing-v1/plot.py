from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
m = json.loads((root / 'metrics.json').read_text())
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
x = np.arange(3)
for shift, split, color in [(-.18, 'train', '#0072B2'), (.18, 'val', '#D55E00')]:
    row = m['splits'][split]['all']
    values = [row['initial_reaction_mean_abs_bp'], *[row['future_mean_abs_bp'][h] for h in ['20', '30']]]
    ax.bar(x + shift, values, width=.36, label=split, color=color)
ax.set(xticks=x, xticklabels=['Initial 5m', 'Subsequent 20m', 'Subsequent 30m'],
       ylabel='Mean absolute cumulative return (bp)',
       title='Different durations; descriptive outcomes, no forecast comparison')
ax.spines[['top', 'right']].set_visible(False)
ax.legend()
fig.savefig(root / 'reaction-timing.png', dpi=160)
