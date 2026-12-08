#!/usr/bin/env python3
"""LLM direction scores for CAMEF events: same-session explanation first, then forecasts; aggregate and industry cross-section.

Scores come from `label_camef_direction.py` (Qwen2.5-7B-Instruct reads the summary text only; expected value of the
letter probabilities for: eq, yld, vol, surp). Per session the scores are averaged over the events assigned to it
(0 if none) and add the products eq*surp, yld*surp, vol*surp, giving 7 features.
Cohort `CAMEF-C1DS-NEXTRV-v1`: train events to 2017-10-04, validation 2017-10-11 to 2021-01-05, test never opened.
Sessions: days present in the Fama-French daily file and in FRED DGS2, DGS10, VIXCLS.

Targets
  aggregate (4)   change in the 2-year yield (bp), 10-year yield (bp), log VIX, and the market return (Fama-French
                  Mkt-RF + RF, percent)
  industry (12)   return of each Fama-French 12-industry portfolio minus the market return, percent, standardised
Horizon h = 0 is the *explanatory control*: the session's own change against the text of that session (not a forecast);
h = 1 is the forecast: the next session after the events' session.
Base: ridge on lagged (one session before the target window) changes of the series, levels, day of week, per-category
event counts (calendar information) and, for industries, the lagged market and own relative return. Text arm: ridge
on the 7 scores fitted to the base residual, one model per target, penalty by 5-fold contiguous-block CV on train
with an h-session purge. Validation scored once; interval = 10-block bootstrap of sessions (blocks of 20); control: the
train score rows are circularly shifted by at least 60 sessions (100 draws, penalty fixed) and scored on real
validation scores.

Pre-specified primaries (Bonferroni 4: intervals at 98.75% must be above zero and the gain above the control's 95th
percentile):
  PC   h = 0, aggregate (mean over the 4 targets): can the scores read news direction at all?
  CS0  h = 0, industry (mean over 12)
  F1   h = 1, aggregate
  CS1  h = 1, industry
The forecast primaries are interpreted only if PC passes. Everything else (per-target gains, per-industry gains, score
subsets, diagonal correlations) is descriptive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_camef_daily_embedding_panel import (  # noqa: E402
    ALPHAS, TRAIN_END, VAL_END, block_ci, cv_choice, load_fred, ridge_fit,
)

ROOT = Path("/Users/a971071/Desktop/project")
FF = Path("/tmp/ff")


def read_ff(path):
    rows = []
    cols = None
    for line in open(path, encoding="latin-1"):
        parts = [p.strip() for p in line.strip().split(",")]
        if parts and len(parts[0]) == 8 and parts[0].isdigit():
            if rows and int(parts[0]) < int(rows[-1][0]):
                break  # second block (equal-weighted) starts
            rows.append(parts)
        elif parts and parts[0] == "" and len(parts) > 3 and cols is None:
            cols = parts[1:]
    d = pd.DataFrame(rows)
    d.index = pd.to_datetime(d[0], format="%Y%m%d")
    d = d.drop(columns=0).astype(float).replace([-99.99, -999.0], np.nan)
    d.columns = cols[: d.shape[1]]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "camef_nextrv/direction_scores.npz"))
    ap.add_argument("--out", default=str(ROOT / "11785-GS-Fuse-person2/results/camef-direction-crosssection-v1"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--events", choices=["all", "session", "nonsession"], default="all",
                    help="post-hoc: keep only events dated on a trading session / on a non-session day (weekend, holiday)")
    ap.add_argument("--horizons", type=int, nargs="+", default=[0, 1],
                    help="post-hoc horizon profile; negative h scores sessions before the events' session (placebo)")
    ap.add_argument("--fred-suffix", default="", help="'_full' uses DGS2_full/DGS10_full (to 2026) instead of the 2019 files")
    ap.add_argument("--draws", type=int, default=100)
    # post-hoc diagnostics (not pre-specified)
    ap.add_argument("--demean-by-type", action="store_true", help="subtract the training mean score of each event type")
    ap.add_argument("--drop-val", nargs=2, default=None, help="exclude validation sessions in [from, to] from scoring")
    ap.add_argument("--val-from", default=None, help="score only validation sessions on or after this date")
    ap.add_argument("--val-to", default=None, help="score only validation sessions on or before this date")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ind = read_ff(FF / "12_Industry_Portfolios_Daily.csv")
    fac = read_ff(FF / "F-F_Research_Data_Factors_daily.csv")
    mkt = fac["Mkt-RF"] + fac["RF"]
    f = pd.concat({"y2": load_fred("DGS2" + args.fred_suffix), "y10": load_fred("DGS10" + args.fred_suffix), "vix": load_fred("VIXCLS")}, axis=1).dropna()
    common = f.index.intersection(ind.index).intersection(mkt.index)
    common = common[(common >= "2008-01-01") & (common <= VAL_END)]
    f, ind, mkt = f.loc[common], ind.loc[common], mkt.loc[common]
    dates = common
    n = len(dates)
    agg_lvl = np.column_stack([f.y2 * 100, f.y10 * 100, np.log(f.vix)])
    # aggregate "changes" per session; market return is already a change
    agg_chg = np.vstack([np.zeros((1, 3)), np.diff(agg_lvl, axis=0)])
    agg = np.column_stack([agg_chg, mkt.values])  # y2, y10, lvix, mkt
    rel = (ind.values - mkt.values[:, None])  # industry relative returns
    AGG = ("d2y", "d10y", "dlvix", "mkt")
    INDS = list(ind.columns)

    ev = pd.read_csv(ROOT / "camef_nextrv/targets.csv", parse_dates=["date"])[["event_id", "date", "event_type"]]
    z = np.load(args.scores, allow_pickle=True)
    sc = pd.DataFrame(z["score"], index=z["event_id"], columns=list(z["keys"]))
    ev = ev[ev.event_id.isin(sc.index)].copy()
    pos = np.searchsorted(dates.values, ev.date.values, side="right") - 1
    on_session = np.isin(ev.date.values, dates.values)
    keep = pos >= 0
    if args.events == "session":
        keep &= on_session
    elif args.events == "nonsession":
        keep &= ~on_session
    results_extra = {"share_events_on_session": float(on_session.mean())}
    ev, pos = ev[keep].copy(), pos[keep]
    S = sc.loc[ev.event_id].values  # eq, yld, vol, surp
    if args.demean_by_type:
        S = S.copy()
        is_tr = (ev.date <= TRAIN_END).values
        for t in ev.event_type.unique():
            m = (ev.event_type.values == t)
            mu_t = S[m & is_tr].mean(0) if (m & is_tr).any() else S[m].mean(0)
            S[m] = S[m] - mu_t
    day_n = np.zeros(n)
    np.add.at(day_n, pos, 1)
    dsum = np.zeros((n, 4))
    np.add.at(dsum, pos, S)
    has = day_n > 0
    dmean = np.zeros_like(dsum)
    dmean[has] = dsum[has] / day_n[has, None]
    feat = np.column_stack([dmean, dmean[:, :3] * dmean[:, 3:4]])  # 7 features
    types = sorted(ev.event_type.unique())
    cnt = np.zeros((n, len(types)))
    for j, t in enumerate(types):
        np.add.at(cnt[:, j], pos[ev.event_type.values == t], 1)
    tot5 = pd.Series(day_n).rolling(5, min_periods=1).sum().values
    dow = np.eye(5)[dates.dayofweek.values][:, :4]
    cal = np.column_stack([dow, np.log1p(cnt), np.log1p(tot5)])

    train_last = int(np.where(dates <= TRAIN_END)[0].max())
    last_val = n - 1
    rng = np.random.default_rng(11)

    def lag_block(Y):
        d5 = pd.DataFrame(Y).rolling(5, min_periods=1).mean().values
        return np.column_stack([Y, d5])

    LB_agg = np.column_stack([lag_block(agg), agg_lvl[:, 2], agg_lvl[:, 0], agg_lvl[:, 1] - agg_lvl[:, 0]])
    results = {"config": {**results_extra, "events": args.events, "n_sessions": n, "n_events": int(len(ev)), "n_event_days": int(has.sum()), "industries": INDS,
                          "score_means": dict(zip(["eq", "yld", "vol", "surp"], S.mean(0).round(3).tolist())),
                          "test_rows_read": 0}}
    # diagnostics: diagonal rank correlations on validation, same session and next session
    from scipy.stats import spearmanr
    va_days = np.where((np.arange(n) > train_last) & has)[0]
    diag = {}
    for h in (0, 1):
        for name, col, tgt in (("yld->d2y", 1, 0), ("yld->d10y", 1, 1), ("vol->dlvix", 2, 2), ("eq->mkt", 0, 3)):
            ii = va_days[va_days + h < n]
            diag[f"h{h}:{name}"] = float(spearmanr(dmean[ii, col], agg[ii + h, tgt])[0])
    results["diag_spearman_val_event_days"] = diag

    for h in args.horizons:
        end = np.arange(n) + h
        ids = np.arange(n)
        valid = (end < n) & (end >= 2) & (ids >= 2)
        tr = ids[valid & (end <= train_last)]
        va = ids[valid & (ids > train_last) & (end <= last_val)]
        if args.drop_val:
            lo_d, hi_d = pd.Timestamp(args.drop_val[0]), pd.Timestamp(args.drop_val[1])
            va = va[~((dates[va] >= lo_d) & (dates[va] <= hi_d))]
        if args.val_from:
            va = va[dates[va] >= pd.Timestamp(args.val_from)]
        if args.val_to:
            va = va[dates[va] <= pd.Timestamp(args.val_to)]
        hp = max(h, 1)

        def target(Y, rows):
            return Y[rows + h]

        def lagged(LB, rows):  # information set: close of the session before the target window
            return LB[rows + h - 1] if h <= 0 else LB[rows]

        def one_group(name, Y, LBg, per_target_lb=None):
            T = Y.shape[1]
            sd = target(Y, tr).std(0)
            Ytr, Yva = target(Y, tr) / sd, target(Y, va) / sd
            base_tr = []
            base_va = []
            for k in range(T):
                lbk = LBg if per_target_lb is None else np.column_stack([LBg, per_target_lb[k]])
                Xtr = np.column_stack([lagged(lbk, tr), cal[tr]])
                Xva = np.column_stack([lagged(lbk, va), cal[va]])
                a = cv_choice(ridge_fit, ALPHAS, Xtr, Ytr[:, k], hp)
                fb = ridge_fit(Xtr, Ytr[:, k], a)
                base_tr.append(fb(Xtr))
                base_va.append(fb(Xva))
            btr, bva = np.column_stack(base_tr), np.column_stack(base_va)
            Rtr = Ytr - btr
            Ftr, Fva = feat[tr], feat[va]
            al = [cv_choice(ridge_fit, ALPHAS, Ftr, Rtr[:, k], hp) for k in range(T)]
            pva = np.column_stack([ridge_fit(Ftr, Rtr[:, k], a)(Fva) for k, a in enumerate(al)])
            e_base = (Yva - bva) ** 2
            e_arm = (Yva - bva - pva) ** 2
            diff = (e_base - e_arm)  # (n_val, T)
            dm = diff.mean(1)
            blk = 20
            res = {"n_train": int(len(tr)), "n_val": int(len(va)), "gain_std_mse": float(dm.mean()),
                   "gain_rel": float(dm.mean() / e_base.mean()),
                   "ci95": block_ci(dm, blk), "ci9875": block_ci(dm, blk, level=0.9875), "alphas": al}
            cg = []
            for _ in range(args.draws):
                off = int(rng.integers(60, len(tr) - 60))
                Fs = np.roll(Ftr, off, axis=0)
                pv = np.column_stack([ridge_fit(Fs, Rtr[:, k], a)(Fva) for k, a in enumerate(al)])
                cg.append(float((e_base - (Yva - bva - pv) ** 2).mean()))
            res["control_mean"], res["control_p95"] = float(np.mean(cg)), float(np.quantile(cg, 0.95))
            per = {}
            names = AGG if name == "agg" else INDS
            for k, nm in enumerate(names):
                lo, hi = block_ci(diff[:, k], blk)
                per[nm] = {"gain_rel": float(diff[:, k].mean() / e_base[:, k].mean()), "ci95": [lo, hi]}
            res["per_target"] = per
            return res

        agg_res = one_group("agg", agg, LB_agg)
        ind_lb = LB_agg  # shared lagged block (market and rates context) plus own lagged relative return per industry
        own = [lag_block(rel[:, [j]]) for j in range(rel.shape[1])]
        ind_res = one_group("ind", rel, np.column_stack([LB_agg, lag_block(mkt.values[:, None])]), per_target_lb=own)
        results[f"h{h}"] = {"aggregate": agg_res, "industry": ind_res}
        print(f"h={h} agg gain {agg_res['gain_rel']*100:.2f}% ci95 {agg_res['ci95']} ctl_p95 {agg_res['control_p95']:.4f} | "
              f"ind gain {ind_res['gain_rel']*100:.2f}% ci95 {ind_res['ci95']} ctl_p95 {ind_res['control_p95']:.4f}", flush=True)
    if 0 in args.horizons and 1 in args.horizons:
        results["primary"] = {"PC": results["h0"]["aggregate"], "CS0": results["h0"]["industry"],
                              "F1": results["h1"]["aggregate"], "CS1": results["h1"]["industry"]}
    (out / f"metrics{args.tag}.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results["diag_spearman_val_event_days"], indent=1))


if __name__ == "__main__":
    main()
