"""Small CPU fixtures checking evaluation data isolation; no real prices."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_calendar_price_baselines import scale_features, choose_ridge


class IsolationTests(unittest.TestCase):
    def test_scaler_ignores_extreme_evaluation_values(self):
        fit = np.array([[0., 2.], [2., 4.], [4., 6.]])
        select = np.array([[10., 12.]])
        score = np.array([[20., 22.]])
        first, transformed = scale_features(fit, select, score)
        changed, other = scale_features(fit, select*1e8, score*-1e9)
        np.testing.assert_array_equal(first.mean_, [2., 4.])
        np.testing.assert_array_equal(first.mean_, changed.mean_)
        np.testing.assert_array_equal(first.scale_, changed.scale_)
        np.testing.assert_array_equal(transformed[0], other[0])
        self.assertEqual(first.n_samples_seen_, len(fit))

    def test_ridge_responds_to_select_not_score(self):
        # A select target near zero favors strong shrinkage; a true linear target
        # favors weak shrinkage. No score data is accepted by the selection API.
        x = np.arange(-10., 11.).reshape(-1, 1)
        y = np.repeat(x, 6, axis=1)
        linear_model, linear_alpha, _ = choose_ridge(x, y, x, y)
        _, zero_alpha, _ = choose_ridge(x, y, x, np.zeros_like(y))
        self.assertEqual(linear_alpha, 1)
        self.assertEqual(zero_alpha, 10000)
        before = linear_model.coef_.copy()
        linear_model.predict(np.array([[1e12]]))
        np.testing.assert_array_equal(before, linear_model.coef_)
        with self.assertRaises(TypeError):
            choose_ridge(x, y, x, y, y_score=np.ones_like(y))


if __name__ == '__main__':
    unittest.main()
