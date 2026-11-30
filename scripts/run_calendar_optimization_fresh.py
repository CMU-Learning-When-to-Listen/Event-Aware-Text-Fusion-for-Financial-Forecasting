#!/usr/bin/env python3
"""Run one fresh recipe from an independently pinned private input cache."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts import run_calendar_optimization as screen
from scripts import prepare_calendar_optimization_inputs as cache

RUN_ID = 'calendar-optimization-fresh-v1'


def load_cached_inputs(path, pin):
    manifest = cache.validate(path, pin, cache.contract())
    folds = {name: SimpleNamespace(**{field: np.load(path / f'{name}-{field}.npy', mmap_mode='r', allow_pickle=False)
                                   for field in cache.FIELDS}) for name in ('fit', 'select')}
    audit = dict(manifest['audit'], fresh_cache_sha256=pin,
                 fresh_runner_sha256=cache.sha(ROOT / 'scripts/run_calendar_optimization_fresh.py'))
    return folds, audit, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True); p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--recipe', choices=tuple(screen.RECIPES), required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--code-commit', required=True)
    p.add_argument('--resume', action='store_true'); p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()
    folds, audit, manifest = load_cached_inputs(args.cache, args.manifest_sha256)
    # The legacy training loop is reused, but cannot read prices in this entry point.
    screen.load_calendar_prices = lambda *a, **kw: (None, None, manifest['cleaning'])
    screen.build_screen_folds = lambda *a, **kw: (folds, audit)
    screen.fit_scales = lambda fit: (manifest['scales']['input'], np.asarray(manifest['scales']['targets']))
    args.clock = 'decision'; args.prices = None; args.run_id = RUN_ID
    screen.SETTINGS.update({k: v for k, v in screen.RECIPES[args.recipe].items() if k != 'objective'})
    screen.SETTINGS['min_lr'] = screen.SETTINGS['lr'] / 10
    screen.run(args)

if __name__ == '__main__': main()
