"""Regenerate the paired-gain figure from published aggregate metrics."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
metrics = json.loads((root / 'metrics.json').read_text())
labels = ['2014–2015', '2016–2017', '2018–May 2019']
fig, ax = plt.subplots(figsize=(8, 3.7), layout='constrained')
for i, (name, fold) in enumerate(metrics['folds'].items()):
    comparison = fold['comparisons']['Multiscale_vs_Short']
    gain = comparison['mean_gain_bp']
    low, high = comparison['ci95_date_blocks']['10']
    ax.errorbar(gain, i, xerr=[[gain-low], [high-gain]], fmt='o',
                capsize=4, color='#247a70')
ax.axvline(0, color='black', lw=.8)
ax.set(yticks=range(3), yticklabels=labels,
       xlabel='MAE gain = short reference error − multiscale error (bp)\nPositive favors multiscale',
       title='Matched 20-session support · paired 10-date-block 95% intervals')
ax.invert_yaxis()
ax.grid(axis='x', alpha=.2)
fig.savefig(root / 'paired-gains.png', dpi=180)
plt.close(fig)
