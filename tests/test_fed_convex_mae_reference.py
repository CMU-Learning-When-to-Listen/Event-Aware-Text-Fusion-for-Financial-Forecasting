import numpy as np
from scripts.run_fed_convex_mae_reference import solve_mae


def test_constant_intercept_and_saturated_bounds():
    x = np.zeros((3, 1)); y = np.array([0., 2., 9.]); w = np.ones(3)
    beta, b, cert = solve_mae(x, y, w, 1.)
    assert b == 2. and beta[0] == 0.
    assert abs(cert['primal'] - 3.) < 1e-8
    assert cert['certified'], cert


def test_hand_solution_slope():
    x = np.array([[-1.], [1.]]); y = np.array([-2., 2.]); w = np.ones(2)
    beta, b, cert = solve_mae(x, y, w, 1.)
    np.testing.assert_allclose(beta, [2.], atol=2e-5)
    assert abs(b) < 2e-5
    assert abs(cert['primal'] - 1.) < 1e-7
    assert cert['certified'], cert


def test_weighted_intercept():
    x = np.zeros((3, 1)); y = np.array([-5., 3., 8.]); w = np.array([1., 4., 1.])
    _, b, cert = solve_mae(x, y, w, 10.)
    assert b == 3.
    assert abs(cert['primal'] - 13 / 6) < 1e-8
    assert cert['certified'], cert


def test_realistic_dimension_all_alphas_certified():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(171, 1024)); y = rng.normal(size=171)
    for alpha in (1., 100., 10000.):
        _, _, cert = solve_mae(x, y, np.ones(171), alpha)
        assert cert['certified'], (alpha, cert)
