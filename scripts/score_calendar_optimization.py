"""Freeze select-only optimization choice before one development-score evaluation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.run_calendar_optimization import RECIPES
from scripts.run_calendar_clock_pair import (build_folds, evaluate, metrics, sha, write_json)
from data.decision_price_endpoints import load_calendar_prices, TRAIN_END
from model.prediction_token_transformer import PredictionTokenTransformer


REFERENCE_ID = 'b2048-lr3e4'


def freeze_choice(candidates):
    """This interface accepts only select MAE, never score arrays or score metrics."""
    if set(candidates) != set(RECIPES):
        raise ValueError('The complete fixed candidate list is required')
    if not all(np.isfinite(v) for v in candidates.values()):
        raise ValueError('Nonfinite select metric')
    return min(candidates, key=lambda key: (candidates[key], key))


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    candidates, paths, fingerprints = {}, {}, {}
    for recipe in RECIPES:
        path = args.reference if recipe == REFERENCE_ID else args.screen_root / recipe
        record = json.loads((path / 'metrics.json').read_text())
        candidates[recipe] = record['selected_select']['mean_mae_bp']
        paths[recipe] = path
        fingerprints[recipe] = sha(path / 'metrics.json')
        if recipe != REFERENCE_ID and record['score_evaluations'] != 0:
            raise ValueError('Screen candidate has already accessed development score')
    winner = freeze_choice(candidates)
    write_json(args.out / 'frozen-choice.json', {'winner': winner, 'select_mae_bp': candidates,
        'candidate_metrics_sha256': fingerprints, 'rule': 'minimum select MAE, ties recipe ID',
        'code_commit': args.code_commit})
    if winner == REFERENCE_ID:
        # Preserve already computed reference score; do not evaluate again.
        source = paths[winner]
        record = json.loads((source / 'metrics.json').read_text())
        write_json(args.out / 'metrics.json', {'winner': winner, 'reused_reference_score': True,
            'new_score_evaluations': 0, 'development_score': record['development_score'],
            'reference_metrics_sha256': sha(source / 'metrics.json')})
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('One GPU required')
    chosen = torch.load(paths[winner] / 'best.pt', map_location='cpu', weights_only=False)
    bars, ordinal, _ = load_calendar_prices(args.prices, upper=TRAIN_END)
    folds, audit = build_folds(bars, ordinal, 'decision')
    for name in ('fit', 'select'):
        for key in ('anchor_digest', 'target_digest'):
            if audit['folds'][name][key] != chosen['config']['folds'][name][key]:
                raise ValueError(f'{name} {key} differs from screen')
    device = torch.device('cuda')
    model = PredictionTokenTransformer(depth=4, dropout=.1).to(device)
    model.load_state_dict(chosen['state_dict'])
    prediction, scored = evaluate(model, folds['score'], chosen['input_scale'],
                                  np.asarray(chosen['target_scale']), device)
    truth = folds['score'].returns
    median = np.median(folds['fit'].returns, axis=0)
    np.savez_compressed(args.out / 'private-score-predictions.npz', prediction=prediction,
                        truth=truth, anchor_times=folds['score'].times.astype(str))
    write_json(args.out / 'metrics.json', {'winner': winner, 'new_score_evaluations': 1,
        'development_score': {'forecast': scored,
            'persistence': metrics(truth, np.zeros_like(truth)),
            'train_median': metrics(truth, np.broadcast_to(median, truth.shape))},
        'best_checkpoint_sha256': sha(paths[winner] / 'best.pt'), 'fold_audit': audit,
        'market_test_scored': False, 'code_commit': args.code_commit})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen-root', 'reference', 'prices', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    run(parser.parse_args())
