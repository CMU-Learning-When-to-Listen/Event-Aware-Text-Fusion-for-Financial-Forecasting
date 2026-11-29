import numpy as np
import pytest
from scripts.analyze_fed_event_precision import date_totals,precision


def test_duplicate_document_at_same_instant_does_not_double_weight():
    a=date_totals([2.,6.],['2020-01-01T14:00','2020-01-02T14:00'])
    b=date_totals([2.,2.,6.],['2020-01-01T14:00','2020-01-01T14:00','2020-01-02T14:00'])
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)


def test_identical_or_constant_pair_cannot_establish_zero_mde():
    dates=[f'2020-01-{i+1:02d}T14:00' for i in range(20)]
    p=precision(np.zeros(20),dates,20.,5,draws=200)
    assert p['status']=='degenerate_not_informative' and p['minimum_detectable_gain_bp'] is None


def test_planning_power_and_scale_behave_consistently():
    dates=np.datetime64('2020-01-01')+np.arange(80)*np.timedelta64(1,'D')
    gains=np.sin(np.arange(80)/4)*.3+np.cos(np.arange(80)/9)*.1
    a=precision(gains,dates.astype(str),20.,5,draws=2000)
    b=precision(2*gains,dates.astype(str),40.,5,draws=2000)
    assert .79<=a['minimum_detectable_effect_positive_ci_probability']<=.81
    assert b['minimum_detectable_gain_bp']==pytest.approx(2*a['minimum_detectable_gain_bp'])
    assert b['minimum_detectable_relative_pct']==pytest.approx(a['minimum_detectable_relative_pct'])
    with pytest.raises(ValueError,match='two event-date blocks'):
        precision(gains[:8],dates[:8].astype(str),20.,5)
