#!/usr/bin/env python3
"""Plot actual private document token counts; never publish the input NPZs."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-dir', required=True, type=Path,
                        help='Directory containing verified train.npz and val.npz')
    parser.add_argument('--out', type=Path, default=Path(__file__).with_name('token-coverage.png'))
    args = parser.parse_args()
    values = {}
    for split, expected in (('train', 171), ('val', 149)):
        with np.load(args.private_dir / (split + '.npz'), allow_pickle=False) as data:
            values[split] = data['doc_token_counts'].copy()
        assert values[split].shape == (expected,)
        assert np.all(values[split] > 0)
    # Common, explicit 1,024-token bins; actual counts, not estimated densities.
    maximum = max(int(v.max()) for v in values.values())
    bins = np.arange(0, ((maximum + 1023)//1024 + 1)*1024, 1024)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
    for ax, (split, counts), color in zip(axes, values.items(), ('#276A9B', '#B66D25')):
        ax.hist(counts, bins=bins, color=color, edgecolor='white', linewidth=.5)
        ax.axvline(2048, color='#833A71', linestyle='--', linewidth=1.5)
        ax.set_ylabel('Documents')
        ax.set_title(f'{split.capitalize()} (n={len(counts)}): median {np.median(counts):,.0f}, max {counts.max():,}', loc='left')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    axes[0].text(.98, .85, 'Dashed line: Qwen 2,048-token comparison prefix\nNot the original Llama token cap', transform=axes[0].transAxes,
                 ha='right', va='top', color='#833A71')
    axes[-1].set_xlabel('Full document length in Qwen tokens (common 1,024-token bins)')
    axes[-1].set_xlim(0, bins[-1])
    fig.suptitle('Complete token coverage: observed document lengths', fontweight='bold')
    fig.savefig(args.out, dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
