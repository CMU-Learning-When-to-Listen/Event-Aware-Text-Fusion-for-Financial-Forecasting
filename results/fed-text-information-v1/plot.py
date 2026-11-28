"""Regenerate the aggregate text-reference figure; no private inputs required."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root / 'metrics.json').read_text())
names = ['TrainMedian', 'EventMetadata', 'TFIDF', 'QwenFirst2048', 'QwenFull', 'Persistence']
labels = ['Train median', 'Metadata Ridge', 'TF-IDF Ridge', 'Qwen first2048 Ridge', 'Qwen full pooled Ridge', 'Persistence']
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={'width_ratios': [1, 1.12]})
ys = np.arange(len(names))
mae = [data['validation'][name]['mean_mae_bp'] for name in names]
ax[0].scatter(mae, ys, s=55, color='#2166ac')
ax[0].set_yticks(ys, labels)
ax[0].invert_yaxis()
ax[0].set_xlabel('Mean +20/+30m MAE (bp; zoomed axis)')
ax[0].set_title('Reused validation: 139 release instants')
for x, y in zip(mae, ys):
    ax[0].annotate(f'{x:.4f}', (x, y), xytext=(5, 6), textcoords='offset points', fontsize=8)
comparisons = ['TFIDF', 'QwenFirst2048', 'QwenFull']
for y, name in enumerate(comparisons):
    result = data['gains_over_metadata'][name]['10']
    lo, hi = result['ci95_bp']; point = result['gain_bp']
    ax[1].errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt='o', capsize=4, color='#b35806')
ax[1].axvline(0, color='.4', linewidth=1)
ax[1].set_yticks(range(3), ['TF-IDF − metadata', 'First2048 − metadata', 'Full pooled − metadata'])
ax[1].invert_yaxis()
ax[1].set_xlabel('MAE gain over metadata (bp; positive = better)')
ax[1].set_title('Paired gain: 10-date block 95% interval')
for a in ax:
    a.grid(axis='x', alpha=.2)
    a.spines[['top', 'right']].set_visible(False)
fig.suptitle('Fixed text/metadata Ridge references: no resolved text advantage', fontsize=13)
fig.text(.5, .02, '171 training documents; all alpha values selected as 10000 using training-only temporal folds. Exploratory; no final test.',
         ha='center', fontsize=8)
fig.tight_layout(rect=[0, .06, 1, .93])
fig.savefig(root / 'text-reference-mae.png', dpi=170)
