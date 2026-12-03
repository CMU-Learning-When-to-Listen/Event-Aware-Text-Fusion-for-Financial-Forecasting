"""Render the saved descriptive comparison; no raw forecasts are loaded."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
metrics = json.loads((p / 'metrics.json').read_text())
rows = [(name, row['mae_bp'], row['signed_residual_bp'])
        for name, row in metrics['metrics'].items()]
fig, ax = plt.subplots(figsize=(8, 3.3))
ax.axis('off')
table = ax.table(cellText=[[name, f'{mae:.6f}', f'{bias:.6f}']
                          for name, mae, bias in rows],
    colLabels=['Forecast', 'MAE (bp)', 'Mean signed residual (bp)'],
    cellLoc='left', colLoc='left', loc='center', colWidths=[.39, .2, .4])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.7)
for (row, column), cell in table.get_celld().items():
    cell.set_linewidth(.35)
    cell.set_edgecolor('#c9ced6')
    cell.set_facecolor('#edf1f6' if row == 0 else '#ffffff')
    if row == 0:
        cell.set_text_props(weight='bold')
fig.suptitle('Matched calendar reference on exposed DEC events',
             fontsize=14, fontweight='bold', y=.98)
fig.text(.5, .06, '57 documents / 55 dates; mean 20/30-minute return MAE; inverse-release-instant weights.\n'
    'Selected development data: descriptive comparison, not independent confirmation.',
    ha='center', fontsize=9, color='#444444')
fig.tight_layout(rect=(0, .1, 1, .91))
fig.savefig(p / 'comparison-table.png', dpi=160)
plt.close(fig)
