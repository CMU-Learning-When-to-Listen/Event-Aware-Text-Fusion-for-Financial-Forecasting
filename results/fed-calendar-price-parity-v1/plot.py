from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
m = json.loads((root / 'metrics.json').read_text())
fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
x = np.arange(2)
for shift, key, label, color in [(-.18, 'strict_eligible_documents', 'Retained documents', '#0072B2'),
        (.18, 'changed_history_timestamps_documents', 'Changed historical windows', '#D55E00')]:
    values = [m['splits'][s][key] for s in ['train', 'val']]
    ax.bar(x + shift, values, width=.36, color=color, label=label)
ax.set(xticks=x, xticklabels=['Train', 'Validation'], ylabel='Documents',
       title='All text membership retained; some price inputs change')
ax.spines[['top', 'right']].set_visible(False)
ax.legend()
fig.savefig(root / 'price-parity.png', dpi=160)
