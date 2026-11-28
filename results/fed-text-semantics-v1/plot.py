"""Regenerate train-only category and predecessor aggregates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
r = json.loads((root / 'metrics.json').read_text())
names = ['Majority', 'TFIDF', 'QwenFirst2048', 'QwenFull']
labels = ['Majority', 'TF-IDF', 'Qwen first2048', 'Qwen full pooled']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'width_ratios': [1.65, 1]})
x = np.arange(4)
for offset, metric, label, color in [(-.18, 'accuracy', 'Accuracy', '#2166ac'),
                                     (.18, 'macro_f1_fixed_five_types', 'Macro F1 (five fixed types)', '#d6604d')]:
    values = [r['pooled_category_probes'][n][metric] for n in names]
    axes[0].bar(x + offset, values, width=.34, color=color, label=label)
    for a, value in zip(x + offset, values):
        axes[0].text(a, value + .015, f'{value:.3f}', ha='center', fontsize=8)
axes[0].set_xticks(x, labels)
axes[0].set_ylim(0, 1)
axes[0].set_title('129 held-forward training documents / 125 instants')
axes[0].legend(fontsize=8, loc='upper left')
axes[0].set_ylabel('Instant-weighted category score')
kinds = ['fomc_statement', 'fomc_minutes']
count = np.array([r['novelty_by_type'][kind]['with_previous'] for kind in kinds])
total = np.array([r['novelty_by_type'][kind]['documents'] for kind in kinds])
axes[1].bar(range(2), count, label='Has strictly past text', color='#4d9221')
axes[1].bar(range(2), total-count, bottom=count, label='Missing history', color='#bdbdbd')
for i, (n, d) in enumerate(zip(count, total)):
    axes[1].text(i, d+1.5, f'{n}/{d}', ha='center')
axes[1].set_xticks(range(2), ['Statements', 'Minutes'])
axes[1].set_ylim(0, 100)
axes[1].set_ylabel('Training documents')
axes[1].set_title('Same-kind past text in this archive')
axes[1].legend(fontsize=8, loc='upper right')
for a in axes:
    a.spines[['top', 'right']].set_visible(False)
    a.grid(axis='y', alpha=.2)
    a.set_axisbelow(True)
fig.suptitle('Category information is accessible; past-text differences are prepared', fontsize=13)
fig.text(.5, .015, 'Train only. No return model or validation score. Fixed classifier alpha100; vocabulary/scaling fit within folds.', ha='center', fontsize=8)
fig.tight_layout(rect=[0, .05, 1, .93])
fig.savefig(root / 'category-and-history.png', dpi=170)
