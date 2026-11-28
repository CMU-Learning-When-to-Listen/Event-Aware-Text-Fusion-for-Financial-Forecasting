"""Timestamp-only audit ignores OHLC and distinguishes clock/label support."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.audit_holdout_support_metadata import (date_only_timeline, fed_support,
    old_window, reconstruct_old)


def test_date_only_loader_never_requires_numeric_ohlc(tmp_path):
    path = tmp_path/'prices.csv'
    path.write_text('date,Open,High,Low,Close\n'
                    '2024-01-03 09:35:00,DO-NOT-PARSE,invalid,invalid,invalid\n'
                    '2024-01-03 09:30:00,DO-NOT-PARSE,invalid,invalid,invalid\n'
                    '2024-01-03 09:30:00,conflicting,irrelevant,price,values\n')
    timeline, report = date_only_timeline(path)
    np.testing.assert_array_equal(timeline, np.array(['2024-01-03T09:30', '2024-01-03T09:35'],
                                                    dtype='datetime64[ns]'))
    assert report['columns_selected'] == ['date']
    assert report['duplicate_timestamp_rows'] == 1


def test_old_clock_uses_prior_row_at_strict_1400_and_validates_saved_metadata():
    timeline = pd.date_range('2024-01-02', '2024-01-05', freq='5min').to_numpy()
    start, anchor, stop = old_window('4/20240103.txt', timeline)
    assert timeline[anchor] == np.datetime64('2024-01-03T13:55')
    assert anchor-start+1 == 35 and stop-anchor-1 == 140
    assert timeline[old_window('1/20240103.txt', timeline)[1]] == np.datetime64('2024-01-03T08:25')
    row = {'role': 'test', 'event_id': '4/20240103.txt', 'start': start, 'anchor': anchor, 'stop': stop,
           'input_start': pd.Timestamp(timeline[start]).strftime('%Y%m%d%H%M%S'),
           'target_end': pd.Timestamp(timeline[stop-1]).strftime('%Y%m%d%H%M%S')}
    assert reconstruct_old(timeline, pd.DataFrame([row]),
                           {'test_events': ['data/event\\4\\20240103.txt']}) == {'4/20240103.txt': (start, anchor, stop)}
    row['anchor'] += 1
    with pytest.raises(ValueError, match='index mismatch'):
        reconstruct_old(timeline, pd.DataFrame([row]), {'test_events': []})


def test_fed_endpoint_clock_uses_reaction_close_origin_and_two_future_closes():
    regular = np.concatenate([pd.date_range(f'2024-01-{day} 09:30', f'2024-01-{day} 16:00', freq='5min').to_numpy()
                              for day in ['02', '03']])
    row = SimpleNamespace(event_id='event', market_et='2024-01-03 14:00', available_et='2024-01-03 14:05',
        target_first_bar='2024-01-03 14:05', input_first_bar='2024-01-03 11:05', input_last_bar='2024-01-03 13:55')
    sessions = {pd.Timestamp('2024-01-03').date(): (pd.Timestamp('2024-01-03 09:30'), pd.Timestamp('2024-01-03 16:00'))}
    support, reason = fed_support(row, regular, sessions)
    assert reason is None
    np.testing.assert_array_equal(support['label_bars'], np.array(['2024-01-03T14:00', '2024-01-03T14:20',
        '2024-01-03T14:30'], dtype='datetime64[ns]'))
    assert len(support['history']) == 35 and len(support['required_path']) == 7
    # A missing intermediate bar disqualifies completeness even if the two endpoints exist.
    missing = regular[regular != np.datetime64('2024-01-03T14:10')]
    assert fed_support(row, missing, sessions)[1] == 'missing_anchor_or_target_bar'
    # Same timestamp on an early-close day is not silently eligible.
    sessions[pd.Timestamp('2024-01-03').date()] = (pd.Timestamp('2024-01-03 09:30'), pd.Timestamp('2024-01-03 13:00'))
    assert fed_support(row, regular, sessions)[1] == 'outside_xnys_session'
