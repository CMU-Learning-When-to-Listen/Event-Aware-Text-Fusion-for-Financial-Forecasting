#!/usr/bin/env python3
"""Session-level standardised targets and no-text baseline predictions for the end-to-end direction fine-tuning study.

Same panel, baseline and definitions as `run_camef_direction_crosssection.py` (CAMEF-C1DS-NEXTRV-v1; train events to
2017-10-04; validation sessions 2017-10 to 2021-01-05 with FRED yields to 2020-12; Ken French 12 industries). For each
horizon h in {0, 1} and each of 16 targets (2-year yield, 10-year yield, log VIX, market return, 12 industry relative
returns) it saves the standardised target Y, the baseline prediction B (ridge, penalty by purged block CV on train) and the
train/validation row masks. Event arrays map every CAMEF event to the session it is assigned to.
Nothing here uses text. Output: one npz, small (a few MB), no source text.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_camef_daily_embedding_panel import ALPHAS, TRAIN_END, VAL_END, cv_choice, load_fred, ridge_fit  # noqa: E402
from run_camef_direction_crosssection import FF, ROOT, read_ff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "camef_nextrv/direction_ft_targets.npz"))
    args = ap.parse_args()

    ind = read_ff(FF / "12_Industry_Portfolios_Daily.csv")
    fac = read_ff(FF / "F-F_Research_Data_Factors_daily.csv")
    mkt = fac["Mkt-RF"] + fac["RF"]
    f = pd.concat({"y2": load_fred("DGS2_full"), "y10": load_fred("DGS10_full"), "vix": load_fred("VIXCLS")}, axis=1).dropna()
    common = f.index.intersection(ind.index).intersection(mkt.index)
    common = common[(common >= "2008-01-01") & (common <= VAL_END)]
    f, ind, mkt = f.loc[common], ind.loc[common], mkt.loc[common]
    dates = common
    n = len(dates)
    agg_lvl = np.column_stack([f.y2 * 100, f.y10 * 100, np.log(f.vix)])
    agg_chg = np.vstack([np.zeros((1, 3)), np.diff(agg_lvl, axis=0)])
    agg = np.column_stack([agg_chg, mkt.values])
    rel = ind.values - mkt.values[:, None]
    Yall = np.column_stack([agg, rel])  # (n, 16): d2y, d10y, dlvix, mkt, 12 industries
    names = ["d2y", "d10y", "dlvix", "mkt"] + list(ind.columns)

    ev = pd.read_csv(ROOT / "camef_nextrv/targets.csv", parse_dates=["date"])[["event_id", "date", "event_type"]]
    pos = np.searchsorted(dates.values, ev.date.values, side="right") - 1
    keep = pos >= 0
    ev, pos = ev[keep].copy(), pos[keep]
    on_session = np.isin(ev.date.values, dates.values)
    day_n = np.zeros(n)
    np.add.at(day_n, pos, 1)
    types = sorted(ev.event_type.unique())
    cnt = np.zeros((n, len(types)))
    for j, t in enumerate(types):
        np.add.at(cnt[:, j], pos[ev.event_type.values == t], 1)
    tot5 = pd.Series(day_n).rolling(5, min_periods=1).sum().values
    dow = np.eye(5)[dates.dayofweek.values][:, :4]
    cal = np.column_stack([dow, np.log1p(cnt), np.log1p(tot5)])

    def lag_block(Y):
        d5 = pd.DataFrame(Y).rolling(5, min_periods=1).mean().values
        return np.column_stack([Y, d5])

    LB_agg = np.column_stack([lag_block(agg), agg_lvl[:, 2], agg_lvl[:, 0], agg_lvl[:, 1] - agg_lvl[:, 0]])
    LB_ind = np.column_stack([LB_agg, lag_block(mkt.values[:, None])])
    own = [lag_block(rel[:, [j]]) for j in range(rel.shape[1])]

    train_last = int(np.where(dates <= TRAIN_END)[0].max())
    last_val = n - 1
    Y = np.full((n, 2, 16), np.nan)
    B = np.full((n, 2, 16), np.nan)
    trv = np.zeros((n, 2), bool)
    vav = np.zeros((n, 2), bool)
    sds = np.zeros((2, 16))
    ids = np.arange(n)
    for hi, h in enumerate((0, 1)):
        end = ids + h
        valid = (end < n) & (end >= 2) & (ids >= 2)
        tr = ids[valid & (end <= train_last)]
        va = ids[valid & (ids > train_last) & (end <= last_val)]
        trv[tr, hi] = True
        vav[va, hi] = True
        hp = max(h, 1)
        sd = Yall[tr + h].std(0)
        sds[hi] = sd
        Y[valid, hi] = Yall[ids[valid] + h] / sd

        def lagged(LB, rows):
            return LB[rows + h - 1] if h <= 0 else LB[rows]

        for k in range(16):
            lbk = LB_agg if k < 4 else np.column_stack([LB_ind, own[k - 4]])
            Xtr = np.column_stack([lagged(lbk, tr), cal[tr]])
            a = cv_choice(ridge_fit, ALPHAS, Xtr, Y[tr, hi, k], hp)
            fb = ridge_fit(Xtr, Y[tr, hi, k], a)
            rows = np.concatenate([tr, va])
            B[rows, hi, k] = fb(np.column_stack([lagged(lbk, rows), cal[rows]]))
        print(f"h={h}: train {len(tr)} val {len(va)}", flush=True)

    train_ev = (ev.date <= TRAIN_END).values
    np.savez_compressed(
        args.out, dates=np.array([str(d.date()) for d in dates]), Y=Y, B=B, trv=trv, vav=vav, sd=sds,
        names=np.array(names), event_id=ev.event_id.values.astype(str), event_session=pos, event_type=ev.event_type.values,
        event_train=train_ev, event_on_session=on_session)
    print("saved", args.out, "events", len(ev), "sessions", n, flush=True)


if __name__ == "__main__":
    main()
