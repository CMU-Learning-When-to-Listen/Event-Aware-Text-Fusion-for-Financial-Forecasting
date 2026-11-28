import numpy as np
import pytest
from scripts.audit_fed_calendar_price_parity import compare_endpoint_targets


def test_endpoint_mapping_uses_future20_and30_minutes():
    six = np.arange(18.).reshape(3, 6)
    assert compare_endpoint_targets(six, six[:, [3, 5]]) == 0
    with pytest.raises(ValueError, match='changed'):
        compare_endpoint_targets(six, six[:, [2, 4]])


def test_target_shape_and_nonfinite_values_fail():
    with pytest.raises(ValueError, match='six new'):
        compare_endpoint_targets(np.zeros((2, 5)), np.zeros((2, 2)))
    six = np.zeros((2, 6));six[0, 3] = np.nan
    with pytest.raises(ValueError, match='changed'):
        compare_endpoint_targets(six, np.zeros((2, 2)))
