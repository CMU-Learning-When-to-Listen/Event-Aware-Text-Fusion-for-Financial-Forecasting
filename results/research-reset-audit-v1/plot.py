from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
s = json.loads((root / 'holdout-exposure.json').read_text())['exact_timestamp_support_audit']['summary']
values = [s['label_bars']['documents_any_prior_test_support'],
          s['label_bars']['documents_all_prior_test_support'],
          s['all_direct_label_bars_in_prior_test_targets_documents'],
          len(s['no_prior_screened_test_support_overlap_documents'])]
labels = ['Any direct Close bar overlaps', 'All three Close bars overlap',
          'All three within old target windows', 'No full-support overlap found']
fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
ax.barh(labels, values, color=['#D55E00'] * 3 + ['#0072B2'])
for i, count in enumerate(values):
    ax.text(count + 1, i, str(count), va='center')
ax.set(xlim=(0, 185), xlabel='Documents out of172; rows are not a partition',
       title='Timestamp-only exposure relative to the examined old C1 campaign')
ax.spines[['top', 'right']].set_visible(False)
fig.savefig(root / 'holdout-exposure.png', dpi=160)
