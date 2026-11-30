#!/usr/bin/env python3
"""Predict the size of the post-release SPX move on FED-PX-REL5-v1 (train fit, validation score).

Target: realized volatility RV(h) = sqrt(sum of squared 5-minute Close log returns, in bp) over the
first h minutes after the decision Close C(T0), for h = 20 and 30. It uses the same decision time,
cohort and weights as the 20/30-minute endpoint task. Only pre-release information is used:
clock time, event type, volatility of the 35 pre-release bars and of the prior 20 sessions.

This is a magnitude (risk) forecast. It cannot change the MAE-optimal point forecast of a
symmetric signed return; it answers a different question than the signed-return comparison.
No test rows are read; no model is selected on validation (all references are fixed below).
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from data.fed_price_dataset import CHANNELS
from data.fed_spx_endpoints import load_endpoint_cohorts
from scripts.build_fed_price_alignment import load_prices, sha256_file
from scripts.score_fed_spx_paired import BOOTSTRAP, bootstrap_gain

BAR = pd.Timedelta(minutes=5)
BARS = {20: 4, 30: 6}
CLOSE = CHANNELS.index("Close")
TYPES = ("fomc_statement", "fomc_minutes", "fed_speech", "fed_testimony", "fed_board_monetary_release")
RIDGE_ALPHA = 1.0
OUT = ROOT / "results/fed-spx-post-release-vol-v1"


def rv_from_closes(closes, n_bars):
    """closes: [..., 7] Close prices starting at the decision Close; RV in bp over n_bars."""
    log_ret = 10_000 * np.diff(np.log(closes[..., : n_bars + 1]), axis=-1)
    return np.sqrt((log_ret ** 2).sum(axis=-1))


def pre_vol(history, last):
    """Per-bar volatility (bp) from the last `last` 5-minute Close returns of the 35-bar input."""
    returns = np.diff(history[:, CLOSE, :], axis=1)[:, -last:]
    return np.sqrt((returns ** 2).mean(axis=1)) + 1e-3


def daily_vol20(bars):
    """Std of up to the previous 20 daily close-to-close returns (at least 5), known before the session opens."""
    day = pd.DatetimeIndex(bars.date).normalize()
    close = pd.Series(bars["Close"].to_numpy(dtype=float), index=day).groupby(level=0).last()
    ret = 10_000 * np.log(close).diff()
    return ret.rolling(20, min_periods=5).std().shift(1)


def ordinary_windows(bars, exclude_dates, last_date):
    """Ordinary-day analogues of release rows: same decision clock, same 35-bar input rule.

    A window starts at the reaction bar (the bar ending at the decision time). Release days and
    anything after the last training day are excluded, so no validation information is used.
    """
    times = pd.DatetimeIndex(bars.date)
    log_close = np.log(bars["Close"].to_numpy(dtype=float))
    close = np.exp(log_close)
    ret_sq = (10_000 * np.diff(log_close)) ** 2
    cum = np.concatenate([[0.0], np.cumsum(ret_sq)])
    n = len(close) - 6
    i = np.arange(35, n)
    window = np.stack([close[i + k] for k in range(7)], axis=1)
    day = times[i].normalize()
    keep = (times[i + 6] - times[i] == 6 * BAR) & (times[i + 6].normalize() == day)
    keep &= times[i + 6] + BAR <= day + pd.Timedelta(hours=16)  # last target bar must end by 16:00, as in the cohort
    keep &= (times[i - 1] + BAR == times[i]) | (times[i - 1].normalize() != day)  # overnight input allowed, as in the cohort
    keep &= (day <= last_date) & ~day.isin(exclude_dates) & (times[i].time >= pd.Timestamp("09:30").time())
    i, window, day = i[keep], window[keep], day[keep]

    def span_vol(count):  # mean squared return over the last `count` input returns, as in pre_vol
        return np.sqrt((cum[i - 1] - cum[i - 1 - count]) / count) + 1e-3

    frame = pd.DataFrame({"clock": (times[i] + BAR).strftime("%H:%M"), "day": day,
                          "p35": np.log(span_vol(34)), "p12": np.log(span_vol(12))})
    for h, nb in BARS.items():
        frame[f"rv{h}"] = rv_from_closes(window, nb)
    return frame


def decision_closes(bars, origins):
    times = pd.DatetimeIndex(bars.date)
    close = bars["Close"].to_numpy(dtype=float)
    out = []
    for origin in origins:
        ids = times.get_indexer(pd.date_range(pd.Timestamp(origin) - BAR, periods=7, freq=BAR))
        if np.any(ids < 0):
            raise ValueError(f"Missing bars for origin {origin}")
        out.append(close[ids])
    return np.asarray(out)


def build_features(cohort, bars, clock_table, d20):
    rows = cohort.rows
    clock = pd.to_datetime(rows.origin_et).dt.strftime("%H:%M")
    seasonal = {h: clock_table[f"rv{h}"].reindex(clock).to_numpy() for h in BARS}
    if any(np.isnan(v).any() for v in seasonal.values()):
        raise ValueError("Decision clock missing from the ordinary-day table")
    market_day = pd.to_datetime(rows.market_et).dt.normalize()
    long_vol = d20.reindex(market_day).to_numpy()
    if np.isnan(long_vol).any():
        raise ValueError("Missing prior-session volatility")
    base = {
        "p35": np.log(pre_vol(cohort.history, 34)),
        "p12": np.log(pre_vol(cohort.history, 12)),
        "d20": np.log(long_vol),
    }
    dummies = np.stack([(rows.event_type == t).to_numpy(float) for t in TYPES], axis=1)
    return seasonal, base, dummies


def fit_ridge(x, y, w):
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    z1 = np.column_stack([np.ones(len(z)), z])
    penalty = RIDGE_ALPHA * np.eye(z1.shape[1])
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(z1.T @ (z1 * w[:, None]) + penalty, z1.T @ (w * y))
    return dict(mean=mean, scale=scale, beta=beta)


def predict_ridge(x, m):
    return np.column_stack([np.ones(len(x)), (x - m["mean"]) / m["scale"]]) @ m["beta"]


def weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


def design(name, seasonal_log, base, dummies):
    cols = [seasonal_log[:, None]]
    if name != "clock":
        cols += [base["p35"][:, None], base["p12"][:, None], base["d20"][:, None]]
    if name == "clock+pre+type":
        cols.append(dummies)
    return np.hstack(cols)


def evaluate(actual, forecast, w, train_log_mean):
    mae = float(np.average(np.abs(actual - forecast), weights=w))
    log_err = np.log(actual) - np.log(forecast)
    rmse_log = float(np.sqrt(np.average(log_err ** 2, weights=w)))
    ref = np.average((np.log(actual) - train_log_mean) ** 2, weights=w)
    return {"mae_bp": mae, "rmse_log": rmse_log, "r2_vs_train_log_mean": float(1 - np.average(log_err ** 2, weights=w) / ref)}


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True, help="frozen SP500.csv")
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cohorts, audit = load_endpoint_cohorts(args.prices)
    bars, _ = load_prices(args.prices)
    d20 = daily_vol20(bars)
    event_days = pd.DatetimeIndex(pd.concat([pd.to_datetime(c.rows.market_et) for c in cohorts.values()]).dt.normalize().unique())
    last_train = pd.to_datetime(cohorts["train"].rows.market_et).dt.normalize().max()
    ordinary = ordinary_windows(bars, event_days, last_train)
    ordinary["d20"] = np.log(d20.reindex(ordinary.day).to_numpy())
    ordinary = ordinary.dropna(subset=["d20"])
    flat_windows = int(((ordinary.rv20 <= 0) | (ordinary.rv30 <= 0)).sum())
    ordinary = ordinary.loc[(ordinary.rv20 > 0) & (ordinary.rv30 > 0)]  # flat filler bars carry no volatility
    clock_table = ordinary.groupby("clock")[[f"rv{h}" for h in BARS]].median()
    clock_counts = ordinary.groupby("clock").size()

    data = {}
    for split, cohort in cohorts.items():
        closes = decision_closes(bars, cohort.rows.origin_et)
        check = 10_000 * np.log(closes[:, [4, 6]] / closes[:, :1])
        if not np.allclose(check, cohort.returns, atol=1e-6):
            raise ValueError("Rebuilt endpoints disagree with the endpoint cohort")
        seasonal, base, dummies = build_features(cohort, bars, clock_table, d20)
        data[split] = dict(
            weights=cohort.weights, dates=pd.to_datetime(cohort.rows.market_et).dt.strftime("%Y-%m-%d").to_numpy(),
            types=cohort.rows.event_type.to_numpy(), seasonal=seasonal, base=base, dummies=dummies,
            rv={h: rv_from_closes(closes, nb) for h, nb in BARS.items()},
        )
    train, val = data["train"], data["val"]
    metrics = {"horizons": {}}
    gains = {}
    for h in BARS:
        y_tr, y_va = train["rv"][h], val["rv"][h]
        w_tr, w_va = train["weights"], val["weights"]
        if np.any(y_tr <= 0) or np.any(y_va <= 0):
            raise ValueError("Zero realized volatility")
        mean_log = float(np.average(np.log(y_tr), weights=w_tr))
        forecasts = {
            "TrainMedian": np.full(len(y_va), weighted_median(y_tr, w_tr)),
            "OrdinaryClockMedian": val["seasonal"][h],
        }
        for name in ("clock", "clock+pre", "clock+pre+type"):
            x_tr = design(name, np.log(train["seasonal"][h]), train["base"], train["dummies"])
            x_va = design(name, np.log(val["seasonal"][h]), val["base"], val["dummies"])
            model = fit_ridge(x_tr, np.log(y_tr), w_tr)
            forecasts[f"Ridge[{name}]"] = np.exp(predict_ridge(x_va, model))
        o_seasonal = np.log(clock_table[f"rv{h}"].reindex(ordinary.clock).to_numpy())
        o_base = {k: ordinary[k].to_numpy() for k in ("p35", "p12", "d20")}
        o_model = fit_ridge(design("clock+pre", o_seasonal, o_base, None), np.log(ordinary[f"rv{h}"].to_numpy()),
                            np.ones(len(ordinary)))
        ordinary_forecast = np.exp(predict_ridge(
            design("clock+pre", np.log(val["seasonal"][h]), val["base"], None), o_model))
        forecasts["OrdinaryDayRidge[clock+pre]"] = ordinary_forecast
        # Per-type mean log excess of training releases over the ordinary-day model (train rows only).
        train_ordinary = predict_ridge(design("clock+pre", np.log(train["seasonal"][h]), train["base"], None), o_model)
        excess = np.log(y_tr) - train_ordinary
        offsets = {t: float(np.average(excess[train["types"] == t], weights=w_tr[train["types"] == t]))
                   for t in TYPES}
        overall = float(np.average(excess, weights=w_tr))
        shift = np.array([offsets.get(t, overall) for t in val["types"]])
        forecasts["OrdinaryDayRidge+TypeOffset"] = ordinary_forecast * np.exp(shift)
        metrics.setdefault("train_type_offsets_log", {})[str(h)] = {"overall": overall, **offsets}
        table = {k: evaluate(y_va, f, w_va, mean_log) for k, f in forecasts.items()}
        by_type = {}
        for t in sorted(set(val["types"])):
            m = val["types"] == t
            by_type[t] = {"rows": int(m.sum()), "mean_rv_bp": float(np.average(y_va[m], weights=w_va[m])),
                          **{k: float(np.average(np.abs(y_va[m] - f[m]), weights=w_va[m])) for k, f in forecasts.items()}}
        reference = np.abs(y_va - forecasts["OrdinaryClockMedian"])
        paired = {}
        for k, f in forecasts.items():
            if k == "OrdinaryClockMedian":
                continue
            gain = (reference - np.abs(y_va - f))[:, None]
            est = float(np.average(gain[:, 0], weights=w_va))
            ci = bootstrap_gain(gain, val["dates"], w_va, BOOTSTRAP)
            paired[k] = {"gain_vs_OrdinaryClockMedian_bp": est, "interval_10d": ci["10"][0], "interval_5d": ci["5"][0]}
        reference_tm = np.abs(y_va - forecasts["TrainMedian"])
        paired_tm = {}
        for k, f in forecasts.items():
            if k == "TrainMedian":
                continue
            gain = (reference_tm - np.abs(y_va - f))[:, None]
            ci = bootstrap_gain(gain, val["dates"], w_va, BOOTSTRAP)
            paired_tm[k] = {"gain_vs_TrainMedian_bp": float(np.average(gain[:, 0], weights=w_va)),
                            "interval_10d": ci["10"][0], "interval_5d": ci["5"][0]}
        contrasts = {}
        for first, second in (("Ridge[clock+pre+type]", "Ridge[clock+pre]"),
                              ("Ridge[clock+pre]", "OrdinaryDayRidge[clock+pre]"),
                              ("Ridge[clock+pre+type]", "OrdinaryDayRidge[clock+pre]"),
                              ("OrdinaryDayRidge+TypeOffset", "OrdinaryDayRidge[clock+pre]"),
                              ("OrdinaryDayRidge+TypeOffset", "Ridge[clock+pre+type]")):
            gain = (np.abs(y_va - forecasts[second]) - np.abs(y_va - forecasts[first]))[:, None]
            ci = bootstrap_gain(gain, val["dates"], w_va, BOOTSTRAP)
            contrasts[f"{second} minus {first}"] = {
                "mae_gain_bp": float(np.average(gain[:, 0], weights=w_va)), "interval_10d": ci["10"][0], "interval_5d": ci["5"][0]}
        premium_series = (np.log(y_va) - np.log(ordinary_forecast))[:, None]
        ci = bootstrap_gain(premium_series, val["dates"], w_va, BOOTSTRAP)
        premium = {"all": {"rows": len(y_va), "mean_log_ratio": float(np.average(premium_series[:, 0], weights=w_va)),
                           "interval_10d": ci["10"][0], "interval_5d": ci["5"][0]}}
        for t in sorted(set(val["types"])):
            m = val["types"] == t
            ci_t = bootstrap_gain(premium_series[m], val["dates"][m], w_va[m], BOOTSTRAP)
            premium[t] = {"rows": int(m.sum()), "mean_log_ratio": float(np.average(premium_series[m, 0], weights=w_va[m])),
                          "interval_10d": ci_t["10"][0] if ci_t["10"] else None}
        metrics["horizons"][str(h)] = {
            "contrasts": contrasts, "event_premium_vs_ordinary_day_model": premium,
            "validation_mean_rv_bp": float(np.average(y_va, weights=w_va)),
            "train_mean_rv_bp": float(np.average(y_tr, weights=w_tr)),
            "forecasts": table, "paired_vs_ordinary_clock": paired, "paired_vs_train_median": paired_tm,
            "by_event_type": by_type,
        }
    metrics["counts"] = audit["splits"]
    metrics["ordinary_windows"] = {"rows": int(len(ordinary)), "flat_windows_dropped": flat_windows, "min_per_clock": int(clock_counts.min())}
    metrics["ridge_alpha"] = RIDGE_ALPHA
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    provenance = {
        "source_commit": git_head(), "python": platform.python_version(),
        "inputs_sha256": audit["input_sha256"], "script_sha256": sha256_file(Path(__file__)),
        "test_rows_read": 0, "model_selection_on_validation": False,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for h, block in metrics["horizons"].items():
        print(f"\n== RV{h}  val mean {block['validation_mean_rv_bp']:.2f}bp (train {block['train_mean_rv_bp']:.2f})")
        for k, v in block["forecasts"].items():
            print(f"  {k:24s} MAE {v['mae_bp']:.3f}  RMSElog {v['rmse_log']:.3f}  R2log {v['r2_vs_train_log_mean']:+.3f}")
        for k, v in block["contrasts"].items():
            print(f"  {k:60s} {v['mae_gain_bp']:+.3f} 10d{np.round(v['interval_10d'],3)} 5d{np.round(v['interval_5d'],3)}")
        for k, v in block["event_premium_vs_ordinary_day_model"].items():
            print(f"  premium {k:30s} n={v['rows']:3d} mean log ratio {v['mean_log_ratio']:+.3f} 10d{np.round(v['interval_10d'],3) if v['interval_10d'] else None}")
        for k, v in block["paired_vs_ordinary_clock"].items():
            print(f"  gain vs OrdinaryClock {k:20s} {v['gain_vs_OrdinaryClockMedian_bp']:+.3f} 10d{np.round(v['interval_10d'],3)}")


if __name__ == "__main__":
    main()
