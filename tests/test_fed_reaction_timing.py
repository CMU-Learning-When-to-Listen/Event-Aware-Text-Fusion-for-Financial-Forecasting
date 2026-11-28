import numpy as np
import pandas as pd
from scripts.audit_fed_reaction_timing import reaction_support, weighted_correlation, describe


def test_reaction_uses_two_exact_intraday_bar_starts():
    market = pd.Timestamp('2020-01-29 14:00')
    times = pd.DatetimeIndex(['2020-01-29 13:55', '2020-01-29 14:00'])
    sessions = {market.date(): (pd.Timestamp('2020-01-29 09:30'), pd.Timestamp('2020-01-29 16:00'))}
    status, ids = reaction_support(market, times, sessions)
    assert status == 'eligible'
    np.testing.assert_array_equal(ids, [0, 1])
    assert reaction_support(market + pd.Timedelta(minutes=1), times, sessions)[0] == 'non_grid_release'
    assert reaction_support(market, times[:1], sessions)[0] == 'missing_reaction_or_previous_bar'


def test_open_and_early_close_do_not_create_a_five_minute_reaction():
    day = pd.Timestamp('2020-11-27')
    sessions = {day.date(): (day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=13))}
    times = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=13), freq='5min')
    for market in [times[0], times[-1]]:
        assert reaction_support(market, times, sessions)[0] == 'reaction_or_previous_bar_outside_session'


def test_constant_reaction_has_no_defined_correlation():
    assert weighted_correlation(np.ones(3), np.arange(3.), np.ones(3)) is None


def test_duplicate_documents_do_not_change_instant_weighted_summary():
    x = np.array([-2., 1., 3.]); y = np.column_stack([x + 1, x - 2])
    instants = np.array(['2020-01-01T14:00', '2020-01-02T14:00', '2020-01-03T14:00'])
    a = describe(x, y, instants)
    ids = np.array([0, 0, 1, 2])
    b = describe(x[ids], y[ids], instants[ids])
    for key in ['initial_reaction_mean_abs_bp', 'initial_reaction_median_abs_bp', 'future_mean_abs_bp', 'signed_reaction_future_correlation']:
        assert a[key] == b[key]
