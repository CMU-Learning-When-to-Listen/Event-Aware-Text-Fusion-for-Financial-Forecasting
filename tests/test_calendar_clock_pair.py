"""Development split isolation and select-only decisions, without GPU training."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import data.decision_price_endpoints as decision
import scripts.run_calendar_clock_pair as pair


def fixture_prices():
    # Sparse separated blocks suffice to exercise both fixed January boundaries;
    # expected ordinals still cover all real sessions between them.
    expected = decision.calendar_grid('2015-12-29', pd.Timestamp('2018-01-05 16:00'))
    days = expected.astype('datetime64[D]')
    keep = ((days < np.datetime64('2016-01-06')) |
            ((days >= np.datetime64('2017-12-27')) & (days <= np.datetime64('2018-01-05'))))
    times = expected[keep]
    values = 1000 + np.arange(len(times), dtype=float) ** 2 / 1000
    bars = pd.DataFrame({'date': times, **{c: values for c in decision.CHANNELS}})
    return bars, np.flatnonzero(keep)


def test_three_folds_purge_union_support_and_match_both_clocks():
    bars, ordinal = fixture_prices()
    dec, da = pair.build_folds(bars, ordinal, 'decision')
    emb, ea = pair.build_folds(bars, ordinal, 'embargo')
    assert not any(da['cross_fold_shared_bars'].values())
    assert da == ea
    for name in ('fit', 'select', 'score'):
        np.testing.assert_array_equal(dec[name].anchors, emb[name].anchors)
        np.testing.assert_array_equal(dec[name].returns, emb[name].returns)
        np.testing.assert_array_equal(dec[name].used_bar_mask, emb[name].used_bar_mask)
    np.testing.assert_array_equal(pair.fit_scales(dec['fit'])[1], pair.fit_scales(emb['fit'])[1])
    # Each boundary's later fold includes at least 35 wholly in-fold past bars.
    assert da['folds']['select']['first_support_start'] >= '2016-01-01'
    assert da['folds']['score']['first_support_start'] >= '2018-01-01'


def test_score_cannot_change_checkpoint_choice():
    curves = [dict(epoch=1, complete_epoch=True, select_mean_mae_bp=2., score_mean_mae_bp=0.),
              dict(epoch=2, complete_epoch=True, select_mean_mae_bp=1., score_mean_mae_bp=100.),
              dict(epoch=3, complete_epoch=False, select_mean_mae_bp=.1, score_mean_mae_bp=-100.)]
    assert pair.select_checkpoint(curves) == 2
    for row in curves:
        row['score_mean_mae_bp'] *= -1000
    assert pair.select_checkpoint(curves) == 2
    with pytest.raises(RuntimeError, match='No complete epoch'):
        pair.select_checkpoint([curves[-1]])


def test_final_score_evaluates_once_and_baseline_median_is_fit_supplied(monkeypatch):
    truth = np.arange(18, dtype=float).reshape(3, 6)
    cohort = SimpleNamespace(returns=truth)
    calls = []
    def fake_evaluate(model, fold, input_scale, target_scale, device):
        calls.append(fold)
        return truth + 1, pair.metrics(truth, truth + 1)
    monkeypatch.setattr(pair, 'evaluate', fake_evaluate)
    median = np.ones(6) * 123
    _, result = pair.score_selected(None, cohort, 1., np.ones(6), median, None)
    assert calls == [cohort]
    assert result['forecast']['mean_mae_bp'] == 1.
    assert result['train_median'] == pair.metrics(truth, np.broadcast_to(median, truth.shape))


def test_price_upper_boundary_skips_original_validation_numeric_conversion(tmp_path, monkeypatch):
    rows = pd.DataFrame({'date': ['2019-05-22 14:00', '2019-05-22 14:05'],
                         **{c: ['100', 'original-validation-not-numeric'] for c in decision.CHANNELS}})
    path = tmp_path / 'prices.csv'
    rows.to_csv(path, index=False)
    monkeypatch.setattr(decision, 'PRICE_SHA256', decision.sha256_file(path))
    bars, _, _ = decision.load_calendar_prices(path, upper=decision.TRAIN_END)
    assert bars.date.tolist() == [pd.Timestamp('2019-05-22 14:00')]
    with pytest.raises(ValueError, match='reserved validation boundary'):
        decision.load_calendar_prices(path, upper=decision.VALIDATION_END + pd.Timedelta(minutes=5))


def test_lr_warmup_and_cosine_follow_examples_not_update_count():
    assert pair.example_lr(100, 100) == pair.example_lr(1000, 1000)
    assert pair.example_lr(200, 100) == pytest.approx(3e-4)
    assert pair.example_lr(6000, 100) == pytest.approx(3e-5)
