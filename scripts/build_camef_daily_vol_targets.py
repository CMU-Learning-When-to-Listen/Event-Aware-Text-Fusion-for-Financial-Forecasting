#!/usr/bin/env python3
"""Feasibility + targets for a large-sample text test: CAMEF event summaries -> next-session volatility surprise.

Rows: events of the date-screened C1 manifest (`purged_split_c1_date_screen_v1.json`), train and validation only
(test event ids are never opened). An event has a date but no release time, so the target is the NEXT session's
realized volatility, which no event text from the date can have been in the price already:

    RV_d      = sqrt(sum of squared 5-minute Close log returns within session d, bp)   (from SP500.csv, 2008 on)
    expected  = ridge of log RV_{t+1} on log RV_t, log mean RV over last 5 and 22 sessions, fitted on all sessions
                up to the last training date (the price-only "HAR" reference)
    surprise  = log RV_{t+1} - expected

Writes `targets.csv` (event_id, split, type, date, rv_next, expected, surprise, weight=1/events that date) and
prints counts. Text is not read here. This is an exploratory ID `CAMEF-C1DS-NEXTRV-v1`, not a team-certified cohort.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST = Path(__file__).resolve().parents[1] / "splits/manifests/purged_split_c1_date_screen_v1.json"


def parse(path):
    parts = path.replace("\\", "/").split("/")
    return parts[-2], parts[-1][:8]


def daily_rv(prices):
    bars = pd.read_csv(prices, usecols=["date", "Close"], parse_dates=["date"])
    bars["day"] = bars.date.dt.normalize()
    bars["ret"] = 10_000 * np.log(bars.Close).diff()
    bars.loc[bars.day != bars.day.shift(), "ret"] = np.nan  # no overnight returns inside a session
    out = bars.groupby("day").agg(rv=("ret", lambda r: float(np.sqrt(np.nansum(np.square(r))))), bars=("ret", "size"),
                                  close=("Close", "last"))
    return out.loc[out.bars >= 70]  # complete or near-complete sessions (78 five-minute bars)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    rows = []
    for split, key in (("train", "train_events"), ("val", "vali_events")):  # test ids are not read
        for p in manifest[key]:
            etype, date = parse(p)
            rows.append({"event_id": f"{etype}_{date}", "split": split, "event_type": int(etype), "date": pd.Timestamp(date)})
    ev = pd.DataFrame(rows)

    rv = daily_rv(args.prices)
    lr = np.log(rv.rv.replace(0, np.nan))
    feats = pd.DataFrame({"y": lr.shift(-1), "d1": lr, "w5": np.log(rv.rv.rolling(5).mean()), "m22": np.log(rv.rv.rolling(22).mean())},
                         index=rv.index).dropna()
    last_train = ev.loc[ev.split == "train", "date"].max()
    fit = feats.loc[feats.index <= last_train]
    x = np.column_stack([np.ones(len(fit)), fit[["d1", "w5", "m22"]].to_numpy()])
    beta = np.linalg.lstsq(x.T @ x + 1e-6 * np.eye(4), x.T @ fit.y.to_numpy(), rcond=None)[0]
    feats["expected"] = np.column_stack([np.ones(len(feats)), feats[["d1", "w5", "m22"]].to_numpy()]) @ beta
    # Event dates need not be sessions (weekends, holidays): use the last session on or before the date as t, so the
    # target session is the first session after the date.
    sessions = feats.index
    pos = sessions.searchsorted(ev.date.to_numpy(), side="right") - 1
    ok = pos >= 0
    ev = ev.loc[ok].copy()
    ev["session"] = sessions[pos[ok]]
    ev = ev.merge(feats[["y", "d1", "w5", "m22", "expected"]], left_on="session", right_index=True, how="left")
    dropped = int(ev.y.isna().sum())
    ev = ev.dropna(subset=["y"]).copy()
    ev["surprise"] = ev.y - ev.expected
    # Same-session variant (event day itself, only for event dates that are sessions): context known before the open.
    f0 = pd.DataFrame({"y0": lr, "c1": lr.shift(1), "c5": np.log(rv.rv.rolling(5).mean()).shift(1), "c22": np.log(rv.rv.rolling(22).mean()).shift(1)},
                      index=rv.index).dropna()
    fit0 = f0.loc[f0.index <= last_train]
    x0 = np.column_stack([np.ones(len(fit0)), fit0[["c1", "c5", "c22"]].to_numpy()])
    beta0 = np.linalg.solve(x0.T @ x0 + 1e-6 * np.eye(4), x0.T @ fit0.y0.to_numpy())
    f0["expected0"] = np.column_stack([np.ones(len(f0)), f0[["c1", "c5", "c22"]].to_numpy()]) @ beta0
    ev = ev.merge(f0[["y0", "c1", "c5", "c22", "expected0"]], left_on="date", right_index=True, how="left")
    ev["surprise0"] = ev.y0 - ev.expected0
    # Signed close-to-close returns (bp), scaled by the HAR volatility forecast (so heavy-tailed days do not dominate).
    cc = 10_000 * np.log(rv.close).diff()
    ev["ret_next"] = cc.shift(-1).reindex(ev.session).to_numpy()
    ev["ret_same"] = cc.reindex(ev.date).to_numpy()
    ev["zret_next"] = ev.ret_next / np.exp(ev.expected)
    ev["zret_same"] = ev.ret_same / np.exp(ev.expected0)
    ev["weight"] = 1.0 / ev.groupby("date")["event_id"].transform("size")
    r2 = 1 - ((fit.y - np.column_stack([np.ones(len(fit)), fit[["d1", "w5", "m22"]].to_numpy()]) @ beta) ** 2).sum() / ((fit.y - fit.y.mean()) ** 2).sum()
    print(f"sessions {len(rv)}, HAR fit sessions {len(fit)}, R2 {r2:.3f}, events dropped (no next session/price) {dropped}")
    print(ev.groupby("split").agg(events=("event_id", "size"), dates=("date", "nunique"), surprise_mean=("surprise", "mean"), surprise_sd=("surprise", "std")))
    print(ev.groupby(["split", "event_type"]).surprise.agg(["size", "mean"]).round(3).unstack(0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
