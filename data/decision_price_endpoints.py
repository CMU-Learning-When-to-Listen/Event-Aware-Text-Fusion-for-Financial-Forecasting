"""Strict XNYS-calendar rolling cohorts with matched embargo/decision clocks.

The price timestamp is assumed to be the start of a five-minute New York bar;
this is an inherited inference, not vendor confirmation. Only permitted train
and validation OHLC are converted to numbers, and no test labels are computed.
The two clocks share anchors, six targets and a conservative union support mask.
"""
from __future__ import annotations

import exchange_calendars as calendars
import numpy as np
import pandas as pd

from data.dense_price_endpoints import CHANNELS, PRICE_SHA256, TRAIN_END, VALIDATION_END, DenseCohort
from scripts.build_fed_price_alignment import sha256_file

FIVE = np.timedelta64(5, 'm')
CLOCK_IDS = {'decision': 'SPX-PX6-CAL-GRID5-DEC-v1',
             'embargo': 'SPX-PX6-CAL-GRID5-EMB-v1'}


def calendar_grid(start, upper):
    """Expected bar starts, ordered across real sessions without holiday gaps."""
    schedule = calendars.get_calendar('XNYS', start=pd.Timestamp(start).normalize(),
                                      end=max(pd.Timestamp(upper).normalize(),
                                              pd.Timestamp(start).normalize() + pd.Timedelta(days=1))).schedule
    pieces = []
    for row in schedule.itertuples():
        op = row.open.tz_convert('America/New_York').tz_localize(None).to_datetime64()
        cl = row.close.tz_convert('America/New_York').tz_localize(None).to_datetime64()
        pieces.append(np.arange(op, cl, FIVE).astype('datetime64[ns]'))
    grid = np.concatenate(pieces) if pieces else np.array([], dtype='datetime64[ns]')
    return grid[grid + FIVE <= np.datetime64(upper)]


def load_calendar_prices(price_csv, upper=VALIDATION_END):
    """Filter chunks immediately; numeric conversion never touches reserved OHLC."""
    upper = pd.Timestamp(upper)
    if pd.isna(upper) or upper > VALIDATION_END:
        raise ValueError('upper must not exceed the reserved validation boundary')
    if sha256_file(price_csv) != PRICE_SHA256:
        raise ValueError('Frozen price hash mismatch')
    pieces = []
    # Raw input is not sorted, so early stopping would silently lose permitted rows.
    for chunk in pd.read_csv(price_csv, usecols=['date', *CHANNELS], parse_dates=['date'],
                             dtype={c: str for c in CHANNELS}, chunksize=50000):
        pieces.append(chunk.loc[chunk.date + pd.Timedelta(minutes=5) <= upper].copy())
    bars = pd.concat(pieces, ignore_index=True).sort_values('date').reset_index(drop=True)
    if bars.empty:
        raise ValueError('No permitted train/validation prices')
    grid = calendar_grid(bars.date.min(), upper)
    ordinal = pd.Index(grid).get_indexer(bars.date.to_numpy(dtype='datetime64[ns]'))
    hm = bars.date.dt.strftime('%H:%M')
    inherited_regular = (hm >= '09:30') & (hm <= '16:00')
    report = {'permitted_rows_before_calendar_filter': len(bars),
              'inherited_regular_rows': int(inherited_regular.sum()),
              'calendar_illegal_rows_in_inherited_regular': int((inherited_regular & (ordinal < 0)).sum()),
              'calendar_excluded_rows': int((ordinal < 0).sum()),
              'expected_calendar_bars': len(grid)}
    bars = bars.loc[ordinal >= 0].copy()
    for channel in CHANNELS:
        bars[channel] = pd.to_numeric(bars[channel], errors='raise')
    duplicate = bars[bars.date.duplicated(keep=False)]
    if len(duplicate) and duplicate.groupby('date')[CHANNELS].nunique().max().max() > 1:
        raise ValueError('Conflicting duplicate permitted calendar bars')
    report['duplicate_calendar_rows_removed'] = int(bars.date.duplicated().sum())
    bars = bars.drop_duplicates('date').reset_index(drop=True)
    ordinal = pd.Index(grid).get_indexer(bars.date.to_numpy(dtype='datetime64[ns]'))
    report['retained_calendar_bars'] = len(bars)
    report['missing_expected_calendar_bars'] = int(len(grid) - len(bars))
    report['observed_ordinal_discontinuities'] = int((np.diff(ordinal) != 1).sum())
    return bars, ordinal, report


def calendar_anchor_indices(times, ordinals, lower, upper, return_report=False):
    """Require contiguous expected support j-35..j+6 and intraday +5..30m targets."""
    times = np.asarray(times, dtype='datetime64[ns]')
    ordinals = np.asarray(ordinals)
    if len(times) != len(ordinals) or np.any(np.diff(times) <= np.timedelta64(0, 'ns')):
        raise ValueError('Expected aligned unique increasing timestamps/ordinals')
    if np.any(ordinals < 0) or np.any(np.diff(ordinals) <= 0):
        raise ValueError('Expected strictly increasing legal calendar ordinals')
    j = np.arange(35, max(35, len(times) - 6))
    bounded = ((times[j - 35] >= np.datetime64(lower)) &
               (times[j + 6] + FIVE <= np.datetime64(upper)))
    intraday = times[j + 6] == times[j] + 6 * FIVE
    gap = np.r_[0, (np.diff(ordinals) != 1).astype(int)]
    prefix = np.cumsum(gap)
    continuous = prefix[j + 6] == prefix[j - 35]
    anchors = j[bounded & intraday & continuous]
    report = {'bounded_intraday_candidate_windows': int((bounded & intraday).sum()),
              'rejected_missing_calendar_support_windows': int((bounded & intraday & ~continuous).sum()),
              'retained_windows': len(anchors)}
    return (anchors, report) if return_report else anchors


def make_clock_cohort(values, times, anchors, input_clock='decision'):
    """Offsets use observed bar END relative to decision END in UTC minutes.

    Same-session embargo ends at -5; overnight/DST gaps remain actual elapsed
    time, while decision history ends at 0 and target positions are +5..30.
    """
    if input_clock not in CLOCK_IDS:
        raise ValueError('input_clock must be decision or embargo')
    times = np.asarray(times, dtype='datetime64[ns]')
    anchors = np.asarray(anchors, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(times), 4) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Expected positive finite OHLC bars')
    shift = 1 if input_clock == 'decision' else 0
    observed_indices = anchors[:, None] + np.arange(-35 + shift, shift)
    observed = values[observed_indices]
    history = (10000 * np.log(observed / observed[:, -1:, 3:4])).transpose(0, 2, 1).astype(np.float32)
    returns = 10000 * np.log(values[anchors[:, None] + np.arange(1, 7), 3] / values[anchors, 3, None])
    utc_end = (pd.DatetimeIndex(times).tz_localize('America/New_York').tz_convert('UTC')
               .tz_localize(None).to_numpy() + FIVE)
    past_minutes = ((utc_end[observed_indices] - utc_end[anchors, None]) /
                    np.timedelta64(1, 'm')).astype(np.float32)
    used = np.zeros(len(times), dtype=bool)
    used[(anchors[:, None] + np.arange(-35, 7)).ravel()] = True
    return DenseCohort(history, returns, anchors, times[anchors], used, past_minutes)


def load_decision_cohorts(price_csv, input_clock='decision'):
    if input_clock not in CLOCK_IDS:
        raise ValueError('input_clock must be decision or embargo')
    bars, ordinal, cleaning = load_calendar_prices(price_csv)
    times = bars.date.to_numpy(dtype='datetime64[ns]')
    values = bars[CHANNELS].to_numpy(dtype=np.float64)
    cohorts, selections = {}, {}
    for name, lower, upper in [('train', times[0], TRAIN_END),
                               ('val', TRAIN_END, VALIDATION_END)]:
        anchors, selections[name] = calendar_anchor_indices(times, ordinal, lower, upper, return_report=True)
        cohorts[name] = make_clock_cohort(values, times, anchors, input_clock)
    shared = int((cohorts['train'].used_bar_mask & cohorts['val'].used_bar_mask).sum())
    if shared:
        raise ValueError('Train and validation share union-support price bars')
    splits = {}
    for name, cohort in cohorts.items():
        used = np.flatnonzero(cohort.used_bar_mask)
        splits[name] = {'rows': len(cohort.anchors),
                        'dates': len(np.unique(cohort.times.astype('datetime64[D]'))),
                        'first_anchor': str(cohort.times[0]) if len(cohort.times) else None,
                        'last_anchor': str(cohort.times[-1]) if len(cohort.times) else None,
                        'first_used_bar': str(times[used[0]]) if len(used) else None,
                        'last_used_bar': str(times[used[-1]]) if len(used) else None,
                        **selections[name]}
    audit = {'cohort_id': CLOCK_IDS[input_clock], 'price_sha256': PRICE_SHA256,
             'input_clock': input_clock, 'information_clock':
                 'decision=anchor_start+5min; observed bar END UTC offsets relative to decision',
             'bar_timestamp_convention': 'bar start in America/New_York; inferred, NOT vendor confirmed',
             'calendar': 'XNYS', 'calendar_package_version': calendars.__version__,
             'calendar_legal_bar_rule': 'start>=session_open and start+5min<=session_close',
             'continuity_rule': 'all 42 union-support expected calendar ordinals consecutive; targets intraday',
             'input_bars': 35, 'horizons_minutes': [5, 10, 15, 20, 25, 30],
             'history_index_offsets': [-34, 0] if input_clock == 'decision' else [-35, -1],
             'history_normalization': '10000*log(OHLC/last_observed_Close)',
             'target_definition': '10000*log(Close[j+s]/Close[j]), s=1..6',
             'used_bar_mask': 'union j-35..j+6 for both clocks',
             'train_upper_bar_end_inclusive': str(TRAIN_END),
             'validation_upper_bar_end_inclusive': str(VALIDATION_END),
             'cross_split_shared_bars': shared, 'test_scored': False,
             'test_labels_computed': False, 'test_ohlc_converted_to_numeric': False,
             'cleaning': cleaning, 'splits': splits}
    return cohorts['train'], cohorts['val'], audit
