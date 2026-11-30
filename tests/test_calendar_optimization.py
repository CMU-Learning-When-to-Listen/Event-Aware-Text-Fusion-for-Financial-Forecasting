"""Verify loss units, logical-batch gradients, and temporal screen isolation."""
import numpy as np
import torch
import pytest
from scripts import run_calendar_optimization as screen
from scripts.score_calendar_optimization import freeze_choice
from tests.test_calendar_clock_pair import fixture_prices


def test_mae_has_equal_raw_horizon_weight_and_global_scale():
    scale = np.array([1., 2., 4., 8., 16., 32.])
    raw_error = torch.tensor([[1., 2., 3., 4., 5., 6.]])
    prediction = raw_error / torch.tensor(scale)
    actual = screen.training_objective(prediction, torch.zeros_like(prediction), scale, 'mae')
    torch.testing.assert_close(actual, raw_error.mean() / scale.mean())


def test_weighted_microbatches_match_full_batch_gradient_without_dropout():
    x = torch.arange(28, dtype=torch.float32).reshape(7, 4) / 20
    y = torch.arange(42, dtype=torch.float32).reshape(7, 6) / 10
    scale = np.arange(1, 7)
    for objective in ('smooth', 'mae'):
        net = torch.nn.Linear(4, 6)
        screen.training_objective(net(x), y, scale, objective).backward()
        expected = [p.grad.clone() for p in net.parameters()]
        net.zero_grad()
        for a in range(0, len(x), 3):
            loss = screen.training_objective(net(x[a:a+3]), y[a:a+3], scale, objective)
            (loss * len(x[a:a+3]) / len(x)).backward()
        for p, value in zip(net.parameters(), expected):
            torch.testing.assert_close(p.grad, value)


def test_screen_constructs_only_purged_fit_and_select():
    bars, ordinal = fixture_prices()
    folds, audit = screen.build_screen_folds(bars, ordinal, 'decision')
    assert set(folds) == {'fit', 'select'}
    assert audit['cross_fold_shared_bars'] == {'fit_select': 0}
    assert folds['select'].times.max() < np.datetime64('2018-01-01')


def test_winner_requires_the_complete_fixed_list_and_select_only_values():
    candidates = {key: float(i) for i, key in enumerate(screen.RECIPES)}
    assert freeze_choice(candidates) == next(iter(screen.RECIPES))
    candidates.pop(next(iter(candidates)))
    with pytest.raises(ValueError, match='complete'):
        freeze_choice(candidates)


def test_candidate_validation_accepts_reference_and_rejects_mismatches(tmp_path, monkeypatch):
    import copy
    import json
    from scripts import score_calendar_optimization as score

    common = {
        'clock': 'decision', 'cohort_id': 'SPX-PX6-CAL-GRID5-DEC-v1',
        'architecture': 'none+Transformer128x4~none~none',
        'precision': 'FP32 parameters/optimizer; BF16 CUDA autocast',
        'price_sha256': score.PRICE_SHA256, 'input_scale': 2., 'target_scale': [1.] * 6,
        'fit_median_bp': [0.] * 6, 'input_scale_policy': 'fit', 'bar_clock': 'clock',
        'time_cap': 'cap', 'folds': {'fit': {'anchor_digest': 'a', 'target_digest': 'b'},
                                     'select': {'anchor_digest': 'c', 'target_digest': 'd'}},
        'cross_fold_shared_bars': {'fit_select': 0}, 'market_test_scored': False,
        'original_validation_labels_computed': False,
        'source_sha256': {p: score.sha(score.ROOT / p) for p in score.SHARED_SOURCES},
    }
    common['source_sha256']['scripts/run_calendar_optimization.py'] = score.sha(score.ROOT / 'scripts/run_calendar_optimization.py')
    ref = tmp_path / 'reference'
    root = tmp_path / 'screen'
    root.mkdir()
    def write(recipe, mutation=None):
        is_ref = recipe == score.REFERENCE_ID
        path = ref if is_ref else root / recipe
        path.mkdir(exist_ok=True)
        cfg = copy.deepcopy(common)
        settings = dict(screen.SETTINGS, **{k: v for k, v in screen.RECIPES[recipe].items() if k != 'objective'})
        settings['min_lr'] = 3e-5 if is_ref else settings['lr'] / 10
        cfg.update(settings=settings, run_id='calendar-clock-pair-v1' if is_ref else 'calendar-optimization-v1',
                   objective=score.REFERENCE_OBJECTIVE if is_ref else screen.RECIPES[recipe]['objective'])
        if not is_ref:
            cfg.update(recipe=recipe, microbatch=screen.MICROBATCH,
                       objective_definition='smooth: per-horizon RMS normalized SmoothL1; mae: raw bp MAE / mean fit target RMS',
                       schedule='examples seen: 2 fit epochs warmup, cosine through epoch60 to one-tenth initial LR',
                       batch_policy='one AdamW step per logical batch; weighted microbatch gradients')
        record = dict(configuration=cfg, run_id=cfg['run_id'], clock='decision', score_evaluations=int(is_ref),
                      selected_epoch=1, epochs_completed=10, stop_reason='select_patience', updates=1,
                      examples_seen=144244, market_test_scored=False, selected_select={'mean_mae_bp': 1.})
        if not is_ref:
            record['recipe'] = recipe
        if mutation:
            mutation(record)
        torch.save({'config': cfg, 'selected_epoch': 1, 'input_scale': 2., 'target_scale': [1.] * 6}, path / 'best.pt')
        record['best_checkpoint_sha256'] = score.sha(path / 'best.pt')
        (path / 'metrics.json').write_text(json.dumps(record))
        return path
    for recipe in screen.RECIPES:
        write(recipe)
    monkeypatch.setattr(score, 'REFERENCE_METRICS_SHA256', score.sha(ref / 'metrics.json'))
    monkeypatch.setattr(score, 'REFERENCE_CHECKPOINT_SHA256', score.sha(ref / 'best.pt'))
    score.validate_candidates(root, ref)
    recipe = 'b8192-lr3e4'
    path = write(recipe, lambda r: r['configuration']['folds']['fit'].update(anchor_digest='wrong'))
    with pytest.raises(ValueError, match='fold mismatch'):
        score.validate_candidates(root, ref)
    path = write(recipe, lambda r: r.update(recipe='wrong'))
    with pytest.raises(ValueError, match='recipe'):
        score.validate_candidates(root, ref)
    path = write(recipe)
    (path / 'best.pt').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='checkpoint hash'):
        score.validate_candidates(root, ref)


def test_score_claim_is_exclusive_across_output_directories(tmp_path):
    from scripts.score_calendar_optimization import claim_score
    frozen = tmp_path / 'frozen.json'
    frozen.write_text('{}')
    receipt = tmp_path / 'score-started.json'
    claim_score(receipt, frozen, tmp_path / 'first', 'winner')
    with pytest.raises(FileExistsError):
        claim_score(receipt, frozen, tmp_path / 'second', 'winner')


def test_gpu_preflight_does_not_claim_score(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import score_calendar_optimization as score
    root = tmp_path / 'screen'
    root.mkdir()
    records = {r: {'selected_select': {'mean_mae_bp': 0. if r == 'b8192-lr3e4' else 1.}}
               for r in screen.RECIPES}
    monkeypatch.setattr(score, 'validate_candidates', lambda *args: (records, {}, {}))
    monkeypatch.setattr(score.torch.cuda, 'device_count', lambda: 0)
    args = SimpleNamespace(out=tmp_path / 'out', screen_root=root, reference=tmp_path / 'ref', code_commit='fixture')
    with pytest.raises(RuntimeError, match='GPU'):
        score.run(args)
    assert not (root / 'score-started.json').exists()
    assert (args.out / 'frozen-choice.json').exists()
