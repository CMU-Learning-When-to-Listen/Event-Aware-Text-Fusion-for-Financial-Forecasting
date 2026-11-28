"""Regenerate aggregate representation diagnostic figure."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
m = json.loads((root / 'metrics.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
names = ['layer_' + str(i) for i in range(1, 5)] + ['final_norm']
for part, color in [('past', '#0072B2'), ('future', '#D55E00')]:
    axes[0].plot(range(5), [m['hidden'][n][part]['sample_centered_rms'] for n in names],
                 'o-', color=color, label=part)
axes[0].set(xticks=range(5), xticklabels=['1', '2', '3', '4', 'Final norm'],
            xlabel='Transformer block', ylabel='Sample-centered hidden RMS',
            title='Representations vary across fit examples')
axes[0].legend()
keys = ['zero_history_fixed_PE', 'reverse_values_fixed_PE', 'next_selected_date_history_fixed_PE']
axes[1].barh(['Zero history', 'Reverse values', 'Reassign date history'],
             [m['interventions'][k]['prediction_delta_abs_mean_bp'] for k in keys], color='#0072B2')
axes[1].set(xlabel='Mean absolute output change (bp)', title='Price interventions change the output')
axes[1].text(.02, .96, 'Joint value/PE permutation: 4.05e-7 bp mean change',
             transform=axes[1].transAxes, va='top', fontsize=8)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(root / 'diagnostics.png', dpi=160)
