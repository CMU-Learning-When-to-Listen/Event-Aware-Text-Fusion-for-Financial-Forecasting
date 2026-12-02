#!/usr/bin/env python3
"""Do daily news counts and stance, aggregated over trailing sessions, improve multi-day volatility forecasts? (CAMEF)

Motivation (literature, abstracts only): Bodilsen (2025, J. Applied Econometrics) reports that macro-news sentiment
improves long-horizon realized-volatility forecasts and that news counts help one-period forecasts. Our earlier CAMEF tests
used event-level text against next-/same-session volatility only. This script tests the session-panel form with
low-dimensional text descriptors and horizons h = 1, 5, 22 sessions. Exploratory cohort `CAMEF-C1DS-NEXTRV-v1`
(train events up to 2017-10-04, validation events 2017-10-11 to 2021-01-05, chronological; test events never opened,
and no price after the last validation event date is used).

Target     y_h(t) = log of the mean of RV over sessions t+1..t+h (RV from 5-minute SP500 Close bars, as in
           `build_camef_daily_vol_targets.py`). Rows are all sessions t whose target window lies inside the period.
Base       ridge on [log RV_t, log 5-session mean RV, log 22-session mean RV] (HAR), fitted on train sessions only.
Text sets  (pre-specified, nothing chosen on validation)
  counts   log(1 + number of events) over the trailing 1 / 5 / 22 sessions (calendar information: scheduled releases
           happen whatever the text says)
  stance   trailing 1/5/22-session mean over events of: tone (hawkish - dovish), |tone|, neutral share, novelty
           (`build_camef_event_stance.py`; stance extractor trained on public FOMC sentences, no price label); 0 when
           the window has no events
  both     counts + stance
Events are assigned to the last session on or before their date (known before the next session starts).
Pre-specified primary tests: `both` at h = 22 and h = 5. Everything else is an ablation. Ridge penalty by 5-fold
contiguous-block CV on train with an h-session purge on each side of the held-out block; validation scored once;
10-block bootstrap resampling contiguous blocks of max(20, 2h) sessions (overlapping targets make daily errors
dependent). Control: the training feature rows are circularly shifted by a random offset of at least 60 sessions (100
draws) and the model is scored on the real validation features. A claim needs the interval above zero AND the real gain
above the control's 95th percentile; with 9 tests the interval alone is not enough (Bonferroni 0.0056).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_camef_daily_vol_targets import daily_rv  # noqa: E402

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
WINDOWS = (1, 5, 22)
HORIZONS = (1, 5, 22)


def ridge_fit(x, y, alpha):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    pen = alpha * np.eye(z.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(z.T @ z + pen, z.T @ y)
    return lambda xn: np.column_stack([np.ones(len(xn)), (xn - mean) / scale]) @ beta


def block_ci(gain, block, reps=2000, seed=0):
    n = len(gain)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(reps, nb))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    draws = gain[idx].mean(1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def fit_model(xb, xt, y, alpha, residual):
    """Return predict(xb_new, xt_new). Joint ridge on [HAR, text] (v1) or HAR OLS + ridge on text for the HAR residual."""
    if not residual:
        f = ridge_fit(np.column_stack([xb, xt]), y, alpha)
        return lambda b, t: f(np.column_stack([b, t]))
    har = ridge_fit(xb, y, 1e-8)
    if xt.shape[1] == 0:
        return lambda b, t: har(b)
    txt = ridge_fit(xt, y - har(xb), alpha)
    return lambda b, t: har(b) + txt(t)


def cv_alpha(xb, xt, y, h, residual, folds=5):
    n = len(y)
    edges = np.linspace(0, n, folds + 1).astype(int)
    best, best_err = None, np.inf
    for alpha in ALPHAS:
        err = 0.0
        for k in range(folds):
            lo, hi = edges[k], edges[k + 1]
            fit = np.r_[np.arange(0, max(lo - h, 0)), np.arange(min(hi + h, n), n)]
            pred = fit_model(xb[fit], xt[fit], y[fit], alpha, residual)(xb[lo:hi], xt[lo:hi])
            err += float(((y[lo:hi] - pred) ** 2).sum())
        if err < best_err:
            best, best_err = alpha, err
    return best


def event_panel(events, sessions):
    """Daily sums of event descriptors on the session index."""
    pos = sessions.searchsorted(events.date.to_numpy(), side="right") - 1
    ok = pos >= 0
    ev = events.loc[ok].copy()
    ev["s"] = pos[ok]
    cols = ["tone", "abs_tone", "neutral", "novelty"]
    daily = np.zeros((len(sessions), 1 + len(cols)))
    np.add.at(daily[:, 0], ev.s.to_numpy(), 1.0)
    for j, c in enumerate(cols, 1):
        np.add.at(daily[:, j], ev.s.to_numpy(), ev[c].to_numpy())
    return daily, cols


def trailing(daily, w):
    c = np.cumsum(np.vstack([np.zeros((1, daily.shape[1])), daily]), axis=0)
    out = np.zeros_like(daily)
    for t in range(len(daily)):
        out[t] = c[t + 1] - c[max(t + 1 - w, 0)]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", required=True)
    p.add_argument("--targets", required=True, help="camef_nextrv/targets.csv (event_id, split, event_type, date)")
    p.add_argument("--stance", required=True, help="event_stance.csv from build_camef_event_stance.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shifts", type=int, default=100)
    p.add_argument("--residual", action="store_true", help="v2: HAR fitted by OLS, text ridge fitted only to the HAR residual")
    args = p.parse_args()

    ev = pd.read_csv(args.targets, usecols=["event_id", "split", "date"], parse_dates=["date"]).merge(pd.read_csv(args.stance), on="event_id")
    if set(ev.split) - {"train", "val"}:
        raise ValueError("Only train/validation events are allowed")
    last_train, val_end = ev.loc[ev.split == "train", "date"].max(), ev.loc[ev.split == "val", "date"].max()
    rv = daily_rv(args.prices)
    rv = rv.loc[rv.index <= val_end]  # nothing after the last validation event date
    sessions = rv.index
    lr = np.log(rv.rv.replace(0, np.nan))
    har = pd.DataFrame({"d1": lr, "w5": np.log(rv.rv.rolling(5).mean()), "m22": np.log(rv.rv.rolling(22).mean())})
    daily, cols = event_panel(ev, sessions)
    feats = {}
    for w in WINDOWS:
        tw = trailing(daily, w)
        cnt = tw[:, 0]
        feats[f"cnt{w}"] = np.log1p(cnt)
        for j, c in enumerate(cols, 1):
            feats[f"{c}{w}"] = np.where(cnt > 0, tw[:, j] / np.maximum(cnt, 1), 0.0)
    feats = pd.DataFrame(feats, index=sessions)
    sets = {"counts": [f"cnt{w}" for w in WINDOWS],
            "stance": [f"{c}{w}" for w in WINDOWS for c in cols]}
    sets["both"] = sets["counts"] + sets["stance"]
    n_last_train = int(sessions.searchsorted(last_train, side="right") - 1)
    results = {"last_train": str(last_train.date()), "val_end": str(val_end.date()), "sessions": len(sessions), "horizons": {}, "test_rows_read": 0}
    for h in HORIZONS:
        y = np.log(rv.rv.rolling(h).mean().shift(-h)).to_numpy()
        valid = np.isfinite(y) & har.notna().all(axis=1).to_numpy()
        pos = np.arange(len(sessions))
        tr = pos[valid & (pos + h <= n_last_train)]
        va = pos[valid & (pos > n_last_train)]
        xb = har.to_numpy()
        none = np.zeros((len(sessions), 0))
        alpha_b = 1.0 if args.residual else cv_alpha(xb[tr], none[tr], y[tr], h, False)
        pred_b = fit_model(xb[tr], none[tr], y[tr], alpha_b, args.residual)(xb[va], none[va])
        err_b = (y[va] - pred_b) ** 2
        ref = float(((y[va] - y[tr].mean()) ** 2).mean())
        entry = {"train_sessions": int(len(tr)), "val_sessions": int(len(va)), "base_alpha": alpha_b, "base_val_mse": float(err_b.mean()),
                 "base_r2_vs_train_mean": float(1 - err_b.mean() / ref), "sets": {}}
        block = max(20, 2 * h)
        for name, fcols in sets.items():
            xt = feats[fcols].to_numpy()
            alpha = cv_alpha(xb[tr], xt[tr], y[tr], h, args.residual)
            err = (y[va] - fit_model(xb[tr], xt[tr], y[tr], alpha, args.residual)(xb[va], xt[va])) ** 2
            gain = err_b - err
            rng = np.random.default_rng(7)
            ctrl = []
            for _ in range(args.shifts):
                off = int(rng.integers(60, len(tr) - 60))
                xs = np.roll(xt[tr], off, axis=0)
                ctrl.append(float((err_b - (y[va] - fit_model(xb[tr], xs, y[tr], alpha, args.residual)(xb[va], xt[va])) ** 2).mean()))
            entry["sets"][name] = {"alpha": alpha, "gain": float(gain.mean()), "gain_share_of_base_mse": float(gain.mean() / err_b.mean()),
                                   "interval": block_ci(gain, block), "control_mean": float(np.mean(ctrl)),
                                   "control_p05_p95": [float(np.percentile(ctrl, 5)), float(np.percentile(ctrl, 95))],
                                   "primary": name == "both" and h in (5, 22)}
            # Post-hoc diagnostics (not used for any choice): validation gain before / from 2020-02-01 (COVID volatility
            # regime) and with other ridge penalties.
            covid = (sessions[va] >= pd.Timestamp("2020-02-01"))
            entry["sets"][name]["post_hoc"] = {
                "gain_before_2020-02": float(gain[~covid].mean()), "gain_from_2020-02": float(gain[covid].mean()),
                "val_sessions_before": int((~covid).sum()), "val_sessions_from": int(covid.sum()),
                "gain_by_alpha": {str(a): float((err_b - (y[va] - fit_model(xb[tr], xt[tr], y[tr], a, args.residual)(xb[va], xt[va])) ** 2).mean())
                                  for a in (1.0, 100.0, 1e4, 1e5, 1e6)}}
            s = entry["sets"][name]
            print(f"h={h:<3} {name:7s} alpha={alpha:<7g} gain {s['gain']:+.5f} ({100 * s['gain_share_of_base_mse']:+.2f}% of base MSE) "
                  f"interval [{s['interval'][0]:+.5f},{s['interval'][1]:+.5f}] control mean {s['control_mean']:+.5f} "
                  f"5-95% [{s['control_p05_p95'][0]:+.5f},{s['control_p05_p95'][1]:+.5f}]", flush=True)
        print(f"h={h:<3} base val MSE {entry['base_val_mse']:.4f}  R2 vs train mean {entry['base_r2_vs_train_mean']:+.3f}  train {len(tr)} val {len(va)}", flush=True)
        results["horizons"][str(h)] = entry
    results["mode"] = "residual (v2)" if args.residual else "joint ridge (v1)"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("metrics_v2_residual.json" if args.residual else "metrics_v1_joint.json")).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
