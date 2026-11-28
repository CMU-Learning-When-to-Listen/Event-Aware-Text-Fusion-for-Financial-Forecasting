"""Boundary contracts for strict calendar support and matched input clocks."""
import numpy as np
import pandas as pd

import data.decision_price_endpoints as decision


def test_calendar_cleaning_removes_regular_and_early_close_starts(tmp_path, monkeypatch):
    times = pd.to_datetime(['2019-07-03 12:55', '2019-07-03 13:00', '2019-07-03 16:00',
                            '2019-07-04 10:00', '2019-07-05 15:55', '2019-07-05 16:00',
                            '2022-01-03 10:00'])
    frame = pd.DataFrame({'date': times, **{c: ['1'] * 6 + ['reserved-not-a-number'] for c in decision.CHANNELS}})
    path = tmp_path / 'prices.csv'
    frame.to_csv(path, index=False)
    monkeypatch.setattr(decision, 'PRICE_SHA256', decision.sha256_file(path))
    bars, ordinal, audit = decision.load_calendar_prices(path)
    assert bars.date.tolist() == [pd.Timestamp('2019-07-03 12:55'), pd.Timestamp('2019-07-05 15:55')]
    assert audit['calendar_illegal_rows_in_inherited_regular'] == 4
    assert len(ordinal) == 2


def test_missing_entire_session_blocks_overnight_history_but_weekend_does_not():
    grid = decision.calendar_grid('2020-01-02', pd.Timestamp('2020-01-06 16:00'))
    keep = grid.astype('datetime64[D]') != np.datetime64('2020-01-03')
    times, ordinal = grid[keep], np.flatnonzero(keep)
    anchors, audit = decision.calendar_anchor_indices(times, ordinal, times[0], times[-1] + decision.FIVE, True)
    monday_open = np.flatnonzero(times == np.datetime64('2020-01-06T09:30'))[0]
    assert monday_open not in anchors
    assert monday_open + 34 not in anchors
    assert monday_open + 35 in anchors
    assert audit['rejected_missing_calendar_support_windows'] == 35
    full = decision.calendar_anchor_indices(grid, np.arange(len(grid)), grid[0], grid[-1] + decision.FIVE)
    assert np.flatnonzero(grid == np.datetime64('2020-01-06T09:30'))[0] in full


def test_missing_open_bar_blocks_next_session_history():
    grid = decision.calendar_grid('2020-01-02', pd.Timestamp('2020-01-03 16:00'))
    keep = grid != np.datetime64('2020-01-03T09:30')
    times = grid[keep]
    anchors = decision.calendar_anchor_indices(times, np.flatnonzero(keep), times[0], times[-1] + decision.FIVE)
    j = np.flatnonzero(times == np.datetime64('2020-01-03T09:35'))[0]
    assert j not in anchors
    assert j + 35 in anchors


def test_two_clocks_share_targets_union_support_and_have_correct_close_offsets():
    times = decision.calendar_grid('2020-03-06', pd.Timestamp('2020-03-09 16:00'))
    j = np.flatnonzero(times == np.datetime64('2020-03-09T09:30'))[0]
    values = (np.arange(len(times), dtype=float)[:, None] ** 2 + 1000) * np.ones((1, 4))
    embargo = decision.make_clock_cohort(values, times, [j], 'embargo')
    current = decision.make_clock_cohort(values, times, [j], 'decision')
    np.testing.assert_array_equal(embargo.returns, current.returns)
    np.testing.assert_array_equal(embargo.used_bar_mask, current.used_bar_mask)
    np.testing.assert_allclose(current.returns[0], 10000 * np.log(values[j + np.arange(1, 7), 3] / values[j, 3]))
    assert not np.array_equal(embargo.history, current.history)
    assert current.past_minutes[0, -1] == 0
    assert embargo.past_minutes[0, -1] == -3875  # DST weekend, prior Friday 16:00 close.
    intraday = decision.make_clock_cohort(values, times, [j + 35], 'embargo')
    assert intraday.past_minutes[0, -1] == -5
    np.testing.assert_array_equal(current.history[:, 3, -1], [0])
    np.testing.assert_array_equal(embargo.history[:, 3, -1], [0])


def test_split_purge_uses_conservative_support_of_both_clocks():
    times = decision.calendar_grid('2020-01-02', pd.Timestamp('2020-01-06 16:00'))
    ordinal = np.arange(len(times))
    cut = np.datetime64('2020-01-03T13:00')
    a = decision.calendar_anchor_indices(times, ordinal, times[0], cut)
    b = decision.calendar_anchor_indices(times, ordinal, cut, times[-1] + decision.FIVE)
    values = np.ones((len(times), 4))
    train = decision.make_clock_cohort(values, times, a, 'decision')
    val = decision.make_clock_cohort(values, times, b, 'embargo')
    assert len(a) and len(b)
    assert not (train.used_bar_mask & val.used_bar_mask).any()
    assert times[a[-1] + 6] + decision.FIVE == cut
    assert times[b[0] - 35] >= cut
