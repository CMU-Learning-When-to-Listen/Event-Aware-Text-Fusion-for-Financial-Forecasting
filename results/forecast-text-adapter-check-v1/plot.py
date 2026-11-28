from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
m = json.loads((root / 'metrics.json').read_text())['synthetic']
fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
for key, name, color in [('joint_mlp', 'Joint MLP', '#0072B2'),
                         ('cross_attention', 'Price-query attention', '#D55E00')]:
    rows = m['results'][key]['trace']
    ax.plot([r['updates'] for r in rows], [r['mse'] for r in rows], label=name, color=color)
ax.axhline(1, linestyle='--', color='grey', label='Analytic additive floor')
ax.set(yscale='log', xlabel='Optimizer updates', ylabel='Four-case synthetic MSE',
       title='Interaction path check; no market generalization measurement')
ax.spines[['top', 'right']].set_visible(False)
ax.legend()
fig.savefig(root / 'interaction-curves.png', dpi=160)
