"""Plot only the fixed numeric-content diagnostic's saved aggregate metrics."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
m=json.loads((p/'metrics.json').read_text())
keys=['fit_median','previous_available_labeled_statement','ridge_raw','ridge_model_default']
labels=['Fit median','Previous public\nparsed target','Raw Qwen\nfixed Ridge','Default Qwen\nfixed Ridge']
values=[m['results'][k]['mean_bound_mae_percentage_points'] for k in keys]
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
bars=ax.bar(labels,values,color=['#9ca3af','#9ca3af','#2563eb','#0d9488'])
ax.bar_label(bars,fmt='%.3f',padding=3)
ax.set_ylim(0,max(values)*1.18)
ax.set_ylabel('Mean target-bound MAE (percentage points)')
ax.set_title('Explicit rate-content probe: 11 later training statements')
ax.spines[['top','right']].set_visible(False)
fig.savefig(p/'figure.png',dpi=170)
