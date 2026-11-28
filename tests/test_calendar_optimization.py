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
