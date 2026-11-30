#!/usr/bin/env python3
"""Freeze seven fresh candidates and score selected/reference once on exposed development."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts import run_calendar_optimization as screen
from scripts import prepare_calendar_optimization_inputs as cache
from scripts.run_calendar_optimization_fresh import RUN_ID, load_cached_inputs
from scripts.score_calendar_optimization import freeze_choice, claim_score
from scripts.run_calendar_clock_pair import build_folds
from data.decision_price_endpoints import load_calendar_prices, TRAIN_END, PRICE_SHA256
from model.prediction_token_transformer import PredictionTokenTransformer

REFERENCE = 'b2048-lr3e4'


def validate_candidates(root, manifest, pin):
    """Read every fresh checkpoint and reject historical or mismatched records."""
    records, fingerprints = {}, {}
    common_commit = None
    for recipe in screen.RECIPES:
        path = root / recipe
        record = json.loads((path / 'metrics.json').read_text())
        cfg = record['configuration']
        settings = dict(manifest['contract']['settings'], **{k:v for k,v in screen.RECIPES[recipe].items() if k != 'objective'})
        settings['min_lr'] = settings['lr'] / 10
        sources = {str(p): screen.sha(ROOT / p) for p in ('scripts/run_calendar_optimization.py',
            'data/decision_price_endpoints.py','data/dense_price_endpoints.py','model/prediction_token_transformer.py')}
        expected = {'run_id': RUN_ID, 'recipe': recipe, 'clock': 'decision',
            'cohort_id': 'SPX-PX6-CAL-GRID5-DEC-v1', 'architecture': 'none+Transformer128x4~none~none',
            'price_sha256': PRICE_SHA256, 'settings': settings, 'source_sha256': sources,
            'fresh_cache_sha256': pin, 'fresh_runner_sha256': cache.sha(ROOT / 'scripts/run_calendar_optimization_fresh.py'),
            'input_scale': manifest['scales']['input'], 'target_scale': manifest['scales']['targets'],
            'fit_median_bp': manifest['scales']['median'], 'cleaning': manifest['cleaning'],
            'folds': manifest['audit']['folds'], 'cross_fold_shared_bars': manifest['audit']['cross_fold_shared_bars'],
            'objective': screen.RECIPES[recipe]['objective'], 'microbatch': screen.MICROBATCH,
            'precision': 'FP32 parameters/optimizer; BF16 CUDA autocast',
            'objective_definition': 'smooth: per-horizon RMS normalized SmoothL1; mae: raw bp MAE / mean fit target RMS',
            'batch_policy': 'one AdamW step per logical batch; weighted microbatch gradients',
            'schedule': 'examples seen: 2 fit epochs warmup, cosine through epoch60 to one-tenth initial LR',
            'time_cap': '1800 cumulative optimizer-step seconds; evaluation/IO excluded; checked between batches',
            'selection_policy': 'all recipes SELECT only; separate root-selected winner can score after screen freezes',
            'input_scale_policy': 'this clock fit-history RMS; the clock effect includes the normalization change',
            'score_policy': 'no score constructed/evaluated during recipe fit; selected winner scored separately',
            'bar_clock': 'bar-start ET inferred, not vendor confirmed; PE uses bar-end UTC offsets',
            'original_validation_labels_computed': False, 'market_test_scored': False}
        if any(cfg.get(k) != v for k,v in expected.items()) or record.get('run_id') != RUN_ID or record.get('recipe') != recipe or record.get('clock') != 'decision':
            raise ValueError(f'{recipe}: fresh configuration mismatch')
        commit = cfg.get('code_commit')
        if not isinstance(commit, str) or len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError(f'{recipe}: invalid code commit')
        if common_commit is None: common_commit = commit
        if commit != common_commit: raise ValueError(f'{recipe}: code commit mismatch')
        if (record.get('score_evaluations') != 0 or record.get('market_test_scored') is not False
                or record.get('stop_reason') not in ('max_epochs','select_patience','training_seconds')
                or not 1 <= record['selected_epoch'] <= record['epochs_completed'] <= settings['max_epochs']
                or record['updates'] <= 0 or record['examples_seen'] <= 0
                or not np.isfinite(record['selected_select']['mean_mae_bp'])):
            raise ValueError(f'{recipe}: incomplete result')
        digest = screen.sha(path / 'best.pt')
        if digest != record['best_checkpoint_sha256']:
            raise ValueError(f'{recipe}: checkpoint hash mismatch')
        state = torch.load(path / 'best.pt', map_location='cpu', weights_only=False)
        if (state['config'] != cfg or state['selected_epoch'] != record['selected_epoch']
                or state['input_scale'] != cfg['input_scale'] or list(state['target_scale']) != cfg['target_scale']):
            raise ValueError(f'{recipe}: checkpoint metadata mismatch')
        # Verify the weight structure before any score access.
        PredictionTokenTransformer(depth=4, dropout=.1).load_state_dict(state['state_dict'], strict=True)
        if not all(torch.isfinite(v).all() for v in state['state_dict'].values()):
            raise ValueError(f'{recipe}: nonfinite weights')
        records[recipe] = record
        fingerprints[recipe] = {'metrics_sha256': screen.sha(path / 'metrics.json'), 'checkpoint_sha256': digest}
    return records, fingerprints


def run(args):
    folds, _, manifest = load_cached_inputs(args.cache, args.manifest_sha256)
    records, fingerprints = validate_candidates(args.screen_root, manifest, args.manifest_sha256)
    scores = {r: records[r]['selected_select']['mean_mae_bp'] for r in screen.RECIPES}
    winner = freeze_choice(scores)
    if records[winner]['configuration']['code_commit'] != args.code_commit:
        raise ValueError('campaign code commit mismatch')
    if torch.cuda.device_count() != 1: raise RuntimeError('Exactly one GPU required')
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = {'run_id': RUN_ID, 'winner': winner, 'select_mae_bp': scores, 'candidates': fingerprints,
              'cache_sha256': args.manifest_sha256, 'code_commit': args.code_commit,
              'scorer_sha256': cache.sha(Path(__file__)), 'rule': 'minimum select MAE, ties recipe ID'}
    screen.write_json(args.out / 'frozen-choice.json', frozen)
    claim_score(args.screen_root / 'score-started.json', args.out / 'frozen-choice.json', args.out, winner)
    # No price score data are opened before full validation, freeze, and exclusive receipt.
    bars, ordinal, _ = load_calendar_prices(args.prices, upper=TRAIN_END)
    all_folds, audit = build_folds(bars, ordinal, 'decision')
    for name in ('fit', 'select'):
        old, new = folds[name], all_folds[name]
        if (not np.array_equal(old.times, new.times) or not np.array_equal(old.anchors, new.anchors)
                or not np.array_equal(old.used_bar_mask, new.used_bar_mask[:len(old.used_bar_mask)])
                or np.any(new.used_bar_mask[len(old.used_bar_mask):])):
            raise ValueError(f'{name}: score construction support mismatch')
    cohort = all_folds['score']; truth = cohort.returns; predictions = {}; metrics = {}
    for recipe in dict.fromkeys((winner, REFERENCE)):
        path = args.screen_root / recipe / 'best.pt'
        if screen.sha(path) != fingerprints[recipe]['checkpoint_sha256']: raise ValueError('checkpoint changed after freeze')
        state = torch.load(path, map_location='cpu', weights_only=False)
        model = PredictionTokenTransformer(depth=4, dropout=.1).to('cuda'); model.load_state_dict(state['state_dict'])
        predictions[recipe], metrics[recipe] = screen.evaluate(model, cohort, manifest['scales']['input'], np.asarray(manifest['scales']['targets']), torch.device('cuda'))
    ref, chosen = predictions[REFERENCE], predictions[winner]
    np.savez_compressed(args.out / 'private-score-predictions.npz', truth=truth, reference=ref, winner=chosen, anchor_times=cohort.times.astype(str))
    screen.write_json(args.out / 'metrics.json', {'run_id': RUN_ID, 'winner': winner, 'reference': REFERENCE,
        'scores': metrics, 'paired_mean_mae_gain_bp': float((np.abs(truth-ref)-np.abs(truth-chosen)).mean()),
        'persistence': screen.metrics(truth, np.zeros_like(truth)),
        'train_median': screen.metrics(truth, np.broadcast_to(manifest['scales']['median'], truth.shape)),
        'fold_audit': audit, 'market_test_scored': False, 'development_score_previously_exposed': True})

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('screen-root','cache','prices','out'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True); p.add_argument('--code-commit', required=True)
    run(p.parse_args())
