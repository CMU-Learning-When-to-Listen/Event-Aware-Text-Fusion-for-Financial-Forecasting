import numpy as np
from scripts.analyze_fed_development_influence import leave_one_date_out, weighted_mae

def test_whole_date_deletion_preserves_and_renormalizes_weights():
    dates = np.array(['a', 'a', 'b', 'c'])
    gains = np.array([1., 3., 10., -2.])
    weights = np.array([.5, .5, 1., 2.])
    actual = leave_one_date_out(gains, weights, dates)
    assert actual['a'] == 2.0
    assert actual['b'] == -2. / 3.
    assert actual['c'] == 6.0
    assert weighted_mae(np.zeros((2,2)), np.array([[1.,3.],[4.,6.]]), np.array([1.,3.])) == 4.25
