"""A03 regressions: calendar close boundaries and retained overnight pollution."""
import numpy as np
import pandas as pd

from data.dense_price_endpoints import anchor_indices
from scripts.audit_dense_information_clock import calendar_support, count_support, worked_clock


def test_calendar_bar_must_end_by_regular_and_early_close():
    times = pd.to_datetime(['2019-07-03 12:55', '2019-07-03 13:00',
                            '2019-07-05 15:55', '2019-07-05 16:00']).to_numpy()
    _, _, legal, early, *_ = calendar_support(times)
    assert legal.tolist() == [True, False, True, False]
    assert early.tolist() == [True, True, False, False]


def test_existing_anchor_policy_can_admit_early_close_pollution_next_session():
    # July 3 is a 13:00 close; July 4 is a holiday. The inherited 16:00
    # filter retains post-close timestamps that become July 5 history.
    times = np.r_[pd.date_range('2019-07-03 09:30', '2019-07-03 16:00', freq='5min').to_numpy(),
                  pd.date_range('2019-07-05 09:30', '2019-07-05 16:00', freq='5min').to_numpy()]
    op, cl, legal, early, *_ = calendar_support(times)
    anchors = anchor_indices(times, op, cl, times[0], times[-1], 5)
    first_next = np.flatnonzero(times == np.datetime64('2019-07-05T09:30'))[0]
    assert first_next in anchors
    counts = count_support(times, np.array([first_next]), legal, early, cl)
    assert counts['history_calendar_illegal_windows'] == 1
    assert counts['history_contains_1600_windows'] == 1
    assert counts['history_contains_early_close_or_later_windows'] == 1
    assert counts['target_full_support_calendar_illegal_windows'] == 0


def test_hand_worked_clock_uses_close_availability_and_excludes_anchor():
    times = pd.date_range('2019-07-05 09:30', '2019-07-05 16:00', freq='5min').to_numpy()
    j = np.flatnonzero(times == np.datetime64('2019-07-05T14:00'))[0]
    example = worked_clock(times, int(j))
    assert pd.Timestamp(example['history_last_close_available']) == pd.Timestamp('2019-07-05 14:00')
    assert pd.Timestamp(example['decision_and_return_denominator_close_available']) == pd.Timestamp('2019-07-05 14:05')
    assert pd.Timestamp(example['future_close_available_by_horizon_minutes']['20']) == pd.Timestamp('2019-07-05 14:25')
    assert pd.Timestamp(example['future_close_available_by_horizon_minutes']['30']) == pd.Timestamp('2019-07-05 14:35')


def test_missing_whole_session_is_distinct_from_normal_weekend():
    from scripts.audit_dense_information_clock import session_gaps
    times = np.r_[pd.date_range('2020-01-02 09:30', '2020-01-02 16:00', freq='5min').to_numpy(),
                  pd.date_range('2020-01-06 09:30', '2020-01-06 16:00', freq='5min').to_numpy()]
    op, cl, legal, early, days, opens, closes = calendar_support(times)
    gaps, missing = session_gaps(times, days, opens, closes)
    assert gaps['entire_calendar_sessions_missing'] == 1
    assert gaps['missing_session_date_examples'] == ['2020-01-03']
    assert gaps['calendar_expected_legal_bars_missing'] == 78
    assert gaps['retained_same_day_nonfive_minute_adjacencies'] == 0
    j = len(times) // 2
    assert j in anchor_indices(times, op, cl, times[0], times[-1], 5)
    support = count_support(times, np.array([j]), legal, early, cl, missing)
    assert support['windows_spanning_missing_calendar_bars'] == 1
