"""Freeze select-only optimization choice before one development-score evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.run_calendar_optimization import RECIPES, SETTINGS, MICROBATCH
from scripts.run_calendar_clock_pair import (build_folds, evaluate, metrics, sha, write_json)
from data.decision_price_endpoints import load_calendar_prices, TRAIN_END, PRICE_SHA256
from model.prediction_token_transformer import PredictionTokenTransformer


REFERENCE_ID = 'b2048-lr3e4'
REFERENCE_METRICS_SHA256 = '79d405be31f59b62f4c7856024e8d6347b0d66a99ca68b973ebb927a434c3af3'
REFERENCE_CHECKPOINT_SHA256 = '0e8e31aa894b55826ca6461857b2ceba7573b2a8e73b4d9c3330e75a3dfaf063'
REFERENCE_OBJECTIVE = 'fit-only per-horizon RMS normalized SmoothL1, mean over six horizons'
SHARED_SOURCES = ('data/decision_price_endpoints.py', 'data/dense_price_endpoints.py',
                  'model/prediction_token_transformer.py')


def validate_candidates(screen_root, reference):
    """Fail closed before choosing or opening score data."""
    paths = {r: reference if r == REFERENCE_ID else screen_root / r for r in RECIPES}
    if sha(reference / 'metrics.json') != REFERENCE_METRICS_SHA256:
        raise ValueError('Reference metrics hash mismatch')
    records, fingerprints = {}, {}
    for recipe, path in paths.items():
        record = json.loads((path / 'metrics.json').read_text())
        config = record['configuration']
        expected = dict(SETTINGS, **{k: v for k, v in RECIPES[recipe].items() if k != 'objective'})
        is_ref = recipe == REFERENCE_ID
        if not is_ref:
            expected['min_lr'] = expected['lr'] / 10
        if config['settings'] != expected:
            raise ValueError(f'{recipe}: settings mismatch')
        if (config['price_sha256'] != PRICE_SHA256 or record['clock'] != 'decision' or config['clock'] != 'decision'
                or config['cohort_id'] != 'SPX-PX6-CAL-GRID5-DEC-v1'
                or config['architecture'] != 'none+Transformer128x4~none~none'
                or config['precision'] != 'FP32 parameters/optimizer; BF16 CUDA autocast'):
            raise ValueError(f'{recipe}: identity mismatch')
        if is_ref:
            if (record['run_id'] != 'calendar-clock-pair-v1' or config['run_id'] != 'calendar-clock-pair-v1'
                    or config['objective'] != REFERENCE_OBJECTIVE or record['score_evaluations'] != 1
                    or record['best_checkpoint_sha256'] != REFERENCE_CHECKPOINT_SHA256):
                raise ValueError('Reference protocol mismatch')
        elif (record['run_id'] != 'calendar-optimization-v1' or record['recipe'] != recipe
              or config['run_id'] != 'calendar-optimization-v1' or config['recipe'] != recipe
              or config['objective'] != RECIPES[recipe]['objective'] or config['microbatch'] != MICROBATCH
              or config['objective_definition'] != 'smooth: per-horizon RMS normalized SmoothL1; mae: raw bp MAE / mean fit target RMS'
              or config['schedule'] != 'examples seen: 2 fit epochs warmup, cosine through epoch60 to one-tenth initial LR'
              or config['batch_policy'] != 'one AdamW step per logical batch; weighted microbatch gradients'
              or record['score_evaluations'] != 0):
            raise ValueError(f'{recipe}: recipe or objective mismatch')
        if (record['market_test_scored'] is not False or config['market_test_scored'] is not False
                or config['original_validation_labels_computed'] is not False
                or record['stop_reason'] not in ('max_epochs', 'select_patience', 'training_seconds')
                or not 1 <= record['selected_epoch'] <= record['epochs_completed'] <= expected['max_epochs']
                or record['updates'] <= 0 or record['examples_seen'] <= 0
                or not np.isfinite(record['selected_select']['mean_mae_bp'])):
            raise ValueError(f'{recipe}: incomplete or invalid training record')
        checkpoint_hash = sha(path / 'best.pt')
        if checkpoint_hash != record['best_checkpoint_sha256']:
            raise ValueError(f'{recipe}: checkpoint hash mismatch')
        checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=False)
        if (checkpoint['config'] != config or checkpoint['selected_epoch'] != record['selected_epoch']
                or checkpoint['input_scale'] != config['input_scale']
                or list(checkpoint['target_scale']) != config['target_scale']):
            raise ValueError(f'{recipe}: checkpoint metadata mismatch')
        records[recipe] = record
        fingerprints[recipe] = {'metrics_sha256': sha(path / 'metrics.json'),
                                'checkpoint_sha256': checkpoint_hash}
    ref = records[REFERENCE_ID]['configuration']
    for recipe, record in records.items():
        config = record['configuration']
        for key in ('price_sha256', 'input_scale', 'target_scale', 'fit_median_bp', 'input_scale_policy', 'bar_clock', 'time_cap'):
            if config[key] != ref[key]:
                raise ValueError(f'{recipe}: {key} mismatch')
        for fold in ('fit', 'select'):
            if config['folds'][fold] != ref['folds'][fold]:
                raise ValueError(f'{recipe}: {fold} fold mismatch')
        if config['cross_fold_shared_bars']['fit_select'] != 0:
            raise ValueError(f'{recipe}: overlapping folds')
        for source in SHARED_SOURCES:
            if config['source_sha256'][source] != ref['source_sha256'][source] or sha(ROOT / source) != ref['source_sha256'][source]:
                raise ValueError(f'{recipe}: source mismatch: {source}')
        if recipe != REFERENCE_ID and config['source_sha256']['scripts/run_calendar_optimization.py'] != sha(ROOT / 'scripts/run_calendar_optimization.py'):
            raise ValueError(f'{recipe}: runner source mismatch')
    return records, paths, fingerprints



def freeze_choice(candidates):
    """This interface accepts only select MAE, never score arrays or score metrics."""
    if set(candidates) != set(RECIPES):
        raise ValueError('The complete fixed candidate list is required')
    if not all(np.isfinite(v) for v in candidates.values()):
        raise ValueError('Nonfinite select metric')
    return min(candidates, key=lambda key: (candidates[key], key))


def claim_score(receipt, frozen_path, output, winner):
    """Atomically claim the campaign before reading development-score data."""
    with receipt.open('x') as stream:
        json.dump({'frozen_choice_sha256': sha(frozen_path),
                   'out': str(output.resolve()), 'winner': winner}, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    records, paths, fingerprints = validate_candidates(args.screen_root, args.reference)
    candidates = {recipe: record['selected_select']['mean_mae_bp'] for recipe, record in records.items()}
    winner = freeze_choice(candidates)
    frozen = {'winner': winner, 'select_mae_bp': candidates,
        'candidate_fingerprints': fingerprints, 'rule': 'minimum select MAE, ties recipe ID',
        'code_commit': args.code_commit}
    write_json(args.out / 'frozen-choice.json', frozen)
    # Exclusive campaign-local receipt prevents accidental repeated scoring via a new --out.
    # It is an operational guard, not tamper-proof access control.
    if winner != REFERENCE_ID and torch.cuda.device_count() != 1:
        raise RuntimeError('One GPU required')
    claim_score(args.screen_root / 'score-started.json', args.out / 'frozen-choice.json', args.out, winner)
    if winner == REFERENCE_ID:
        # Preserve already computed reference score; do not evaluate again.
        source = paths[winner]
        record = json.loads((source / 'metrics.json').read_text())
        write_json(args.out / 'metrics.json', {'winner': winner, 'reused_reference_score': True,
            'new_score_evaluations': 0, 'development_score': record['development_score'],
            'reference_metrics_sha256': sha(source / 'metrics.json')})
        return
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
        'reference_development_score': records[REFERENCE_ID]['development_score'],
        'reference_metrics_sha256': fingerprints[REFERENCE_ID]['metrics_sha256'],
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
