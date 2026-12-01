import numpy as np
import pandas as pd
import pytest
from scripts.prepare_event_distribution_inputs import reorder_chunks, fit_metadata, event_ages, build_chunk_batch
from scripts.audit_fed_text_semantics import previous_public
from scripts.run_fed_price_text_references import physical_support
from scripts.run_fed_text_information import instant_weights


def row(day, kind='fomc_statement'):
    t = pd.Timestamp(day, tz='America/New_York')
    return {'event_id': str(t), 'event_type': kind, 'market_et': t.isoformat(),
            'text_cutoff_utc': t.tz_convert('UTC').isoformat()}


def test_ragged_reordering_and_membership():
    bank = np.arange(4 * 1024, dtype=np.float32).reshape(4, 1024)
    ordered, offsets, lengths = reorder_chunks(['b', 'a'], ['a', 'b'], bank, np.array([0, 1, 4]), np.array([12, 34]))
    np.testing.assert_array_equal(offsets, [0, 3, 4]); np.testing.assert_array_equal(lengths, [34, 12])
    np.testing.assert_array_equal(ordered, bank[[1, 2, 3, 0]])
    with pytest.raises(ValueError): reorder_chunks(['a', 'a'], ['a', 'b'], bank, np.array([0, 1, 4]), np.array([12, 34]))
    with pytest.raises(ValueError): reorder_chunks(['a', 'b'], ['a', 'b'], bank, np.array([0, 0, 4]), np.array([12, 34]))


def test_fit_only_weighted_scaler():
    raw = np.arange(60, dtype=np.float32).reshape(4, 15)
    weights = instant_weights(['a', 'a', 'b', 'c'])
    z, mean, scale = fit_metadata(raw, np.array([0, 1, 2]), weights)
    altered = raw.copy(); altered[3] += 10000
    zz, other_mean, other_scale = fit_metadata(altered, np.array([0, 1, 2]), weights)
    np.testing.assert_allclose(mean, other_mean); np.testing.assert_allclose(scale, other_scale)
    np.testing.assert_allclose(z[:3], zz[:3]); np.testing.assert_allclose(np.average(z[:3], axis=0, weights=weights[:3]), 0, atol=1e-6)


def test_prior_cutoffs_age_and_missing():
    rows = [row('2017-01-03 14:00'), row('2017-02-03 14:00'), row('2017-02-03 14:00', 'fomc_minutes'), row('2017-03-03 14:00')]
    donors = previous_public(rows)
    np.testing.assert_array_equal(donors, [-1, 0, -1, 1])
    anchors = np.array(['2017-01-03T14:00', '2017-02-03T14:00', '2017-02-03T14:00', '2017-03-03T14:00'], dtype='datetime64[m]')
    current, prior = event_ages(rows, anchors, donors)
    np.testing.assert_allclose(current, np.log1p(5/60)); assert prior[0] == prior[2] == 0 and prior[1] > 0
    with pytest.raises(ValueError): event_ages(rows, anchors, np.array([1, 0, -1, 1]))
    bad = list(rows); bad[0] = dict(rows[0], text_cutoff_utc='2017-01-04T00:00:00+00:00')
    with pytest.raises(ValueError): event_ages(bad, anchors, donors)


def test_physical_support_keeps_real_gaps():
    anchor = np.array(['2018-01-02T10:00'], dtype='datetime64[m]')
    support = physical_support(anchor, np.array([[-20, -5]], dtype=np.float32))[0]
    end = pd.Timestamp('2018-01-02 10:05', tz='America/New_York').tz_convert('UTC').value
    assert end - 20*60*10**9 in support and end - 5*60*10**9 in support
    assert end - 10*60*10**9 not in support
    assert end + 30*60*10**9 in support


def test_batch_padding_and_null_prior():
    bank = np.arange(6 * 1024, dtype=np.float32).reshape(6, 1024)
    offsets = np.array([0, 1, 3, 6]); donors = np.array([-1, 0, 1])
    current, past = build_chunk_batch(bank, offsets, donors, np.array([.1, .2, .3]), np.array([0, 4, 5]), np.array([0, 2]))
    assert current[0].shape == (2, 3, 1024) and past[0].shape == (2, 2, 1024)
    np.testing.assert_array_equal(current[1], [[False, True, True], [False, False, False]])
    np.testing.assert_array_equal(past[1], [[True, True], [False, False]])
    np.testing.assert_array_equal(past[0][1], bank[1:3])
    np.testing.assert_array_equal(past[2][1], [5, 5])
    with pytest.raises(ValueError): build_chunk_batch(bank, offsets, donors, np.zeros(3), np.zeros(3), [3])
