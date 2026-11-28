from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
m = json.loads((root / 'metrics.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
keys = ['train_quantiles', 'past_rms_quantiles', 'gbdt_quantiles']
axes[0].bar(['Train quantiles', 'Past RMS', 'Quantile GBDT'],
            [m['fold_metrics']['score'][k]['raw']['mean_pinball_bp'] for k in keys], color='#0072B2')
axes[0].set(ylabel='Mean pinball loss (bp)', title='Separate conditional-risk endpoint')
for i, (name, row) in enumerate(m['paired_score_raw_pinball'].items()):
    lo, hi = row['date_blocks']['10']['ci95_bp']
    axes[1].errorbar(row['gain_bp'], i, xerr=[[row['gain_bp']-lo], [hi-row['gain_bp']]],
                     fmt='o', color='#0072B2', capsize=4)
axes[1].set(yticks=range(3), yticklabels=['Past RMS vs train', 'GBDT vs train', 'GBDT vs past RMS'],
            xlabel='Raw pinball gain (bp), 95% date-block interval', title='Positive favors candidate')
axes[1].axvline(0, color='grey', linewidth=1)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(root / 'risk-comparison.png', dpi=160)
