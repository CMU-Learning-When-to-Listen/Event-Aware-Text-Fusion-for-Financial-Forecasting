import numpy as np
import pytest
from scripts.run_pretrained_price_reference import common_support, median_returns


def test_support_respects_context_boundaries_and_gaps():
    t = np.datetime64('2014-01-01T09:30') + np.arange(600) * np.timedelta64(5, 'm')
    o = np.arange(600)
    anchors = np.array([510, 511, 520, 590])
    np.testing.assert_array_equal(common_support(t, o, anchors, t[0], t[-1] + np.timedelta64(5, 'm')), [511, 520, 590])
    o[515:] += 1
    np.testing.assert_array_equal(common_support(t, o, anchors, t[0], t[-1] + np.timedelta64(5, 'm')), [])


def test_median_transform_preserves_six_steps_and_rejects_bad_prices():
    anchor = np.array([100.])
    p = np.array([[100., 101., 102., 103., 104., 105.]])
    np.testing.assert_allclose(median_returns(p, anchor), 10000 * np.log(p / 100))
    with pytest.raises(ValueError):
        median_returns(np.zeros((1, 6)), anchor)
