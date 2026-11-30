import numpy as np
import pandas as pd

from scripts.run_fed_spx_post_release_vol import (
    daily_vol20, fit_ridge, ordinary_windows, predict_ridge, pre_vol, rv_from_closes, weighted_median,
)
from test_fed_price_alignment import make_prices


def test_rv_is_root_sum_of_squared_five_minute_returns():
    closes = np.array([[100.0, 100.1, 100.1, 99.9, 100.0, 100.3, 100.3]])
    steps = 10_000 * np.diff(np.log(closes[0]))
    assert np.isclose(rv_from_closes(closes, 6)[0], np.sqrt((steps ** 2).sum()))
    assert np.isclose(rv_from_closes(closes, 4)[0], np.sqrt((steps[:4] ** 2).sum()))


def test_pre_vol_uses_only_last_returns():
    history = np.zeros((1, 4, 35))
    history[0, 3, :] = np.linspace(0, 1, 35) ** 2 * 10
    last12 = np.diff(history[0, 3])[-12:]
    assert np.isclose(pre_vol(history, 12)[0], np.sqrt((last12 ** 2).mean()) + 1e-3)


def test_ordinary_windows_exclude_event_days_and_future_days():
    bars = make_prices("2008-03-03", "2008-03-28", with_filler=False)
    exclude = pd.DatetimeIndex([pd.Timestamp("2008-03-10")])
    last = pd.Timestamp("2008-03-21")
    windows = ordinary_windows(bars, exclude, last)
    assert len(windows)
    assert pd.Timestamp("2008-03-10") not in set(windows.day)
    assert windows.day.max() <= last
    assert windows.clock.min() >= "09:35" and windows.clock.max() <= "15:30"  # the sixth target bar must end by 16:00


def test_daily_vol_is_known_before_the_session():
    bars = make_prices("2008-03-03", "2008-05-30", with_filler=False)
    vol = daily_vol20(bars)
    day = pd.Timestamp("2008-04-15")
    changed = bars.copy()
    changed.loc[pd.DatetimeIndex(changed.date).normalize() == day, "Close"] *= 1.5
    assert np.isclose(daily_vol20(changed)[day], vol[day])  # that day's own prices do not enter its feature
    assert not np.isclose(daily_vol20(changed)[day + pd.Timedelta(days=1)], vol[day + pd.Timedelta(days=1)])


def test_ridge_recovers_linear_relation_and_weighted_median():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 2))
    y = 1.0 + 2.0 * x[:, 0] - 0.5 * x[:, 1]
    model = fit_ridge(x, y, np.ones(500))
    assert np.allclose(predict_ridge(x, model), y, atol=0.05)
    assert weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 0.1])) == 2.0
