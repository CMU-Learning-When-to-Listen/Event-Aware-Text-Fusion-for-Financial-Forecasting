"""Hand-computed proper scores and fit-only risk calibration, without market fits."""
import numpy as np
import pytest

from scripts.run_calendar_price_features import past_only_features
from scripts.run_calendar_risk_quantiles import (GBDT, QUANTILES, RMS_FEATURE,
    PastRMSQuantiles, TrainQuantiles, interval80_metrics, pinball_by_example,
    quantile_metrics, tree_specifications)


def test_pinball_and_interval_scores_match_manual_values():
    y = np.full((1, 6), 2.)
    prediction = np.broadcast_to([0., 1., 3.], (1, 6, 3))
    loss = pinball_by_example(y, prediction)
    np.testing.assert_allclose(loss, np.broadcast_to([.2, .5, .1], (1, 6, 3)))
    result = quantile_metrics(y, prediction)
    assert result['raw']['mean_pinball_bp'] == pytest.approx(.8/3)
    assert result['raw_adjacent_quantile_crossing_rate'] == 0
    assert result['rearranged_interval80']['mean_interval_score_bp'] == 3
    assert result['rearranged_interval80']['coverage'] == 1
    assert result['rearranged_interval80']['mean_width_bp'] == 3
    upper_miss = interval80_metrics(np.full((1, 6), 5.), np.zeros((1, 6)), np.full((1, 6), 3.))
    lower_miss = interval80_metrics(np.full((1, 6), -2.), np.zeros((1, 6)), np.full((1, 6), 3.))
    assert upper_miss['mean_interval_score_bp'] == lower_miss['mean_interval_score_bp'] == 23


def test_crossing_keeps_raw_proper_loss_and_predeclared_sorted_interval():
    y = np.full((1, 6), 2.)
    crossed = np.broadcast_to([3., 1., 0.], (1, 6, 3))
    result = quantile_metrics(y, crossed)
    assert result['raw']['mean_pinball_bp'] == pytest.approx(3.2/3)
    assert result['rearranged']['mean_pinball_bp'] == pytest.approx(.8/3)
    assert result['raw_adjacent_quantile_crossing_rate'] == 1
    assert result['raw_endpoint_crossing_rate'] == 1
    assert result['raw_interval80'] is None
    assert result['raw_interval80_defined_for_all_rows'] is False
    assert result['rearranged_interval80']['mean_interval_score_bp'] == 3
    with pytest.raises(ValueError):
        pinball_by_example(y, np.zeros((1, 6, 2)))


def test_unconditional_quantiles_are_fit_only_and_reused_for_any_query_count():
    y = np.repeat(np.array([[-10.], [0.], [10.]]), 6, axis=1)
    baseline = TrainQuantiles().fit(y)
    np.testing.assert_allclose(baseline.predict(2), np.broadcast_to([-8., 0., 8.], (2, 6, 3)))
    before = baseline.quantiles_.copy()
    baseline.predict(100)
    np.testing.assert_array_equal(before, baseline.quantiles_)
    with pytest.raises(TypeError):
        baseline.predict(1, targets=np.ones((1, 6)))


def test_rms_floor_and_standardized_quantiles_use_only_fit_and_are_scale_equivariant():
    rms = np.array([1., 2., 4.])
    # Identical y/rms across fit rows: calibrated forecasts must scale exactly
    # with receiving past RMS, regardless of horizon normalization convention.
    coefficients = np.arange(1., 7.)
    y = rms[:, None]*coefficients[None, :]
    baseline = PastRMSQuantiles().fit(rms, y)
    assert baseline.floor_bp_ == pytest.approx(1.2)
    before_floor = baseline.floor_bp_
    before_quantiles = baseline.standardized_quantiles_.copy()
    forecast = baseline.predict(np.array([5., 10.]))
    np.testing.assert_allclose(forecast[1], 2*forecast[0])
    baseline.predict(np.array([1e20]))
    assert baseline.floor_bp_ == before_floor
    np.testing.assert_array_equal(baseline.standardized_quantiles_, before_quantiles)
    zero_reference = PastRMSQuantiles().fit(np.zeros(3), np.zeros((3, 6)))
    assert zero_reference.floor_bp_ == 1
    assert np.isfinite(zero_reference.predict(np.zeros(2))).all()
    with pytest.raises(ValueError):
        baseline.predict(np.array([-1.]))


def test_rms_feature_excludes_overnight_changes_and_factory_is_fixed_18_models():
    close = np.arange(-34., 1.)*2
    history = np.array([[close-.5, close+1, close-1, close]])
    times = np.arange(-170., 1., 5)[None, :]
    # One artificial overnight price jump must be excluded from the C02 RMS.
    times[:, :-1] -= 1000
    history[:, :, -1] += 1000
    feature, names = past_only_features(history, times, np.array(['2018-01-02T12:00'], dtype='datetime64[m]'))
    assert feature[0, names.index(RMS_FEATURE)] == 2
    trees = tree_specifications()
    assert len(trees) == 18
    for (h, qi), tree in trees.items():
        params = tree.get_params()
        assert params['loss'] == 'quantile'
        assert params['quantile'] == QUANTILES[qi]
        for name, value in GBDT.items():
            assert params[name] == value
