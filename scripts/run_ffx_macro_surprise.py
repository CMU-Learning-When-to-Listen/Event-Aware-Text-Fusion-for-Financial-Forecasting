#!/usr/bin/env python3
"""US macro releases: do numerical surprises (actual - Forex Factory consensus) move daily markets? (M0/M1/M2, no text)

Exploratory cohort `FFX-USMACRO-DAILY-v1` (not team-certified). Release-day panel, 2008-2019:
  train 2008-01-02 .. 2015-12-31, validation 2016-01-01 .. 2019-12-31, scored once. 2020 onward is reserved: calendar rows
  and prices after 2019-12-31 are dropped on read.
Calendar: Hugging Face `Ehsanrs2/Forex_Factory_Calendar` (`results/forexfactory-calendar-audit-v1`). The timestamp carries the
  scraper's Tehran offset and is mostly a date-only placeholder, so the LOCAL DATE is used and release times are taken from the
  official schedules: 08:30 ET (BLS, BEA, DOL claims), 10:00 ET (ISM). All are before the 16:00 close, so the reaction session
  is the release date if it is a session, else the next session.
Types (14): NFP, unemployment rate, average hourly earnings, CPI, core CPI, PPI, core PPI, retail sales, core retail sales,
  advance GDP, core PCE, initial claims, ISM manufacturing, ISM services. Surprise = actual - forecast, divided by the
  training-period standard deviation of that type's surprise.
Targets on the reaction session t: change of the 2-year and 5-year Treasury yield (FRED DGS2/DGS5, bp, t-1 to t), S&P 500
  close-to-close return (bp, 5-minute bars), and the volatility surprise log RV_t - HAR forecast (as in
  `build_camef_daily_vol_targets.py`, same-session form, HAR fitted on train sessions).
Models (ridge, penalty by purged contiguous 5-fold CV on train):
  M0 price only: constant + previous-session value of the target (yields, returns); HAR forecast already removed (volatility)
  M1 M0 + dummies for which release types fall on day t (calendar)
  M2 M1 + standardised surprises per type (signed for yields and returns; absolute for volatility)
Pre-specified primary: M2 vs M1 for each target (4 tests; Bonferroni level 0.0125 for intervals). Expected: strong for
  2-year yields (well documented), weaker for the S&P 500. Validation gain in MSE, 10-release-day block bootstrap; control:
  surprises permuted among training release days of the same type (100 draws). M3 (+ text) is a later step.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_camef_daily_vol_targets import daily_rv  # noqa: E402

TYPES = {"nfp": "Non-Farm Employment Change", "unemp": "Unemployment Rate", "ahe": "Average Hourly Earnings m/m",
         "cpi": "CPI m/m", "core_cpi": "Core CPI m/m", "ppi": "PPI m/m", "core_ppi": "Core PPI m/m",
         "retail": "Retail Sales m/m", "core_retail": "Core Retail Sales m/m", "gdp_adv": "Advance GDP q/q",
         "core_pce": "Core PCE Price Index m/m", "claims": "Unemployment Claims", "ism_mfg": "ISM Manufacturing PMI",
         "ism_svc": "ISM Services PMI"}
TRAIN_END, VAL_END = pd.Timestamp("2015-12-31"), pd.Timestamp("2019-12-31")
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def num(s):
    s = s.astype(str).str.replace(r"[%KMBT<>,]", "", regex=True).str.strip()
    return pd.to_numeric(s, errors="coerce")


def load_calendar(path):
    df = pd.read_csv(path, dtype=str)
    df = df[(df.Currency == "USD") & df.Event.isin(TYPES.values())].drop_duplicates(["DateTime", "Event"]).copy()
    df["date"] = pd.to_datetime(df.DateTime.str[:10])
    df = df[(df.date >= "2008-01-01") & (df.date <= VAL_END)]
    inv = {v: k for k, v in TYPES.items()}
    df["type"] = df.Event.map(inv)
    df["surprise_raw"] = num(df.Actual) - num(df.Forecast)
    return df.dropna(subset=["surprise_raw"])[["date", "type", "surprise_raw", "Actual", "Forecast"]]


def ridge(x, y, alpha):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    z = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    pen = alpha * np.eye(z.shape[1])
    pen[0, 0] = 0
    b = np.linalg.solve(z.T @ z + pen, z.T @ y)
    return lambda xn: np.column_stack([np.ones(len(xn)), (xn - mu) / sd]) @ b


def cv_alpha(x, y, folds=5, purge=2):
    n = len(y)
    edges = np.linspace(0, n, folds + 1).astype(int)
    errs = {}
    for a in ALPHAS:
        e = 0.0
        for k in range(folds):
            lo, hi = edges[k], edges[k + 1]
            fit = np.r_[np.arange(0, max(lo - purge, 0)), np.arange(min(hi + purge, n), n)]
            e += float(((y[lo:hi] - ridge(x[fit], y[fit], a)(x[lo:hi])) ** 2).sum())
        errs[a] = e
    return min(errs, key=errs.get)


def block_ci(g, block=10, reps=4000, seed=0):
    n = len(g)
    idx = ((np.random.default_rng(seed).integers(n, size=(reps, -(-n // block)))[..., None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    d = g[idx].mean(1)
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.quantile(d, 0.00625)), float(np.quantile(d, 0.99375))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calendar", required=True)
    p.add_argument("--prices", required=True, help="SP500.csv 5-minute bars")
    p.add_argument("--fred-dir", required=True, help="DGS2.csv, DGS5.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shuffles", type=int, default=100)
    p.add_argument("--train-end", default="2015-12-31", help="last training day (default: exploratory split)")
    p.add_argument("--val-end", default="2019-12-31", help="last scored day; later rows are never read")
    p.add_argument("--clip", type=float, default=0.0, help="post-hoc option: clip standardised surprises to +-clip (0 = off)")
    p.add_argument("--score-start", default=None, help="post-hoc option: score only days from this date")
    args = p.parse_args()
    global TRAIN_END, VAL_END
    TRAIN_END, VAL_END = pd.Timestamp(args.train_end), pd.Timestamp(args.val_end)

    cal = load_calendar(args.calendar)
    rv = daily_rv(args.prices)
    rv = rv.loc[rv.index <= VAL_END]
    sessions = rv.index
    pos = sessions.searchsorted(cal.date.to_numpy(), side="left")
    cal = cal[pos < len(sessions)].copy()
    cal["session"] = sessions[pos[pos < len(sessions)]]
    audit = {"rows": int(len(cal)), "moved_to_next_session": int((cal.session != cal.date).sum()),
             "per_type": cal.groupby("type").size().to_dict()}
    tr_mask = cal.session <= TRAIN_END
    sd = cal[tr_mask].groupby("type").surprise_raw.std()
    cal["z"] = cal.surprise_raw / cal.type.map(sd)
    if args.clip:
        cal["z"] = cal.z.clip(-args.clip, args.clip)
    types = list(TYPES)
    day = cal.pivot_table(index="session", columns="type", values="z", aggfunc="sum").reindex(columns=types).fillna(0.0)
    present = cal.assign(one=1.0).pivot_table(index="session", columns="type", values="one", aggfunc="max").reindex(columns=types).fillna(0.0)
    present = present.reindex(day.index)

    # targets
    lr = np.log(rv.rv.replace(0, np.nan))
    har = pd.DataFrame({"y0": lr, "c1": lr.shift(1), "c5": np.log(rv.rv.rolling(5).mean()).shift(1),
                        "c22": np.log(rv.rv.rolling(22).mean()).shift(1)}).dropna()
    fit = har[har.index <= TRAIN_END]
    xh = np.column_stack([np.ones(len(fit)), fit[["c1", "c5", "c22"]].to_numpy()])
    beta = np.linalg.lstsq(xh, fit.y0.to_numpy(), rcond=None)[0]
    vol_surprise = har.y0 - np.column_stack([np.ones(len(har)), har[["c1", "c5", "c22"]].to_numpy()]) @ beta
    spx = 10_000 * np.log(rv.close).diff()
    targets = {"spx_ret": spx, "vol_surprise": vol_surprise}
    for s in ("DGS2", "DGS5"):
        f = pd.read_csv(Path(args.fred_dir) / f"{s}.csv", na_values=".")
        f.columns = ["date", "v"]
        f["date"] = pd.to_datetime(f.date)
        f = f[f.date <= VAL_END].dropna().set_index("date").v
        targets[f"d{s.lower()}"] = 100 * f.diff()

    results = {"audit": audit, "train_end": str(TRAIN_END.date()), "val_end": str(VAL_END.date()), "test_rows_read": 0, "targets": {}}
    for name, series in targets.items():
        lag = series.shift(1)
        d = pd.DataFrame({"y": series, "lag": lag}).reindex(day.index)
        ok = d.notna().all(axis=1).to_numpy()
        idx_days = day.index[ok]
        y = d.y.to_numpy()[ok]
        x0 = np.zeros((ok.sum(), 0)) if name == "vol_surprise" else d[["lag"]].to_numpy()[ok]
        x1 = np.column_stack([x0, present.to_numpy()[ok]])
        zs = day.to_numpy()[ok]
        x2 = np.column_stack([x1, np.abs(zs) if name == "vol_surprise" else zs])
        tr = np.flatnonzero(idx_days <= TRAIN_END)
        va = np.flatnonzero((idx_days > TRAIN_END) & (idx_days >= pd.Timestamp(args.score_start or "1900-01-01")))
        preds = {}
        for m, x in (("M0", x0), ("M1", x1), ("M2", x2)):
            if x.shape[1] == 0:
                preds[m] = (np.full(len(va), y[tr].mean()), None)
            else:
                a = cv_alpha(x[tr], y[tr])
                preds[m] = (ridge(x[tr], y[tr], a)(x[va]), a)
        err = {m: (y[va] - pr) ** 2 for m, (pr, _) in preds.items()}
        entry = {"train_days": int(len(tr)), "val_days": int(len(va)), "val_mse": {m: float(e.mean()) for m, e in err.items()},
                 "alpha": {m: a for m, (_, a) in preds.items()}, "comparisons": {}}
        for a_, b_ in (("M1", "M0"), ("M2", "M1"), ("M2", "M0")):
            g = err[b_] - err[a_]
            ci = block_ci(g)
            entry["comparisons"][f"{a_}_vs_{b_}"] = {"gain": float(g.mean()), "share": float(g.mean() / err[b_].mean()),
                                                      "ci95": ci[:2], "ci_bonferroni": ci[2:]}
        # control: surprises permuted among training release days of the same type
        rng = np.random.default_rng(5)
        a2 = preds["M2"][1]
        ctrl = []
        ztr = zs[tr]
        for _ in range(args.shuffles):
            zp = zs.copy()
            for j in range(zs.shape[1]):
                rows = tr[ztr[:, j] != 0]
                zp[rows, j] = zs[rng.permutation(rows), j]
            xp = np.column_stack([x1, np.abs(zp) if name == "vol_surprise" else zp])
            ctrl.append(float((err["M1"] - (y[va] - ridge(xp[tr], y[tr], a2)(x2[va])) ** 2).mean()))
        entry["comparisons"]["M2_vs_M1"]["control_mean"] = float(np.mean(ctrl))
        entry["comparisons"]["M2_vs_M1"]["control_p95"] = float(np.percentile(ctrl, 95))
        # in-sample (train) coefficients of M2 on raw scale for interpretation
        xt = np.column_stack([np.ones(len(tr)), x2[tr]])
        coef = np.linalg.lstsq(xt, y[tr], rcond=None)[0][-len(types):]
        entry["train_ols_surprise_coef"] = dict(zip(types, np.round(coef, 3).tolist()))
        results["targets"][name] = entry
        c = entry["comparisons"]["M2_vs_M1"]
        print(f"{name:13s} train {len(tr)} val {len(va)}  MSE M0 {entry['val_mse']['M0']:.3f} M1 {entry['val_mse']['M1']:.3f} "
              f"M2 {entry['val_mse']['M2']:.3f} | M2 vs M1 gain {c['gain']:+.3f} ({100 * c['share']:+.1f}%) 95% [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] "
              f"Bonf [{c['ci_bonferroni'][0]:+.3f},{c['ci_bonferroni'][1]:+.3f}] control mean {c['control_mean']:+.3f} p95 {c['control_p95']:+.3f}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
