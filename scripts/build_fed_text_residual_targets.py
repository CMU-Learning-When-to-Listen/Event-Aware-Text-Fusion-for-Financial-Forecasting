#!/usr/bin/env python3
"""Labels and price context for the residual text reader (no text, no test rows).

Per release of FED-PXTX-ALL-REL5-v2 (train 171 / val 149 after the two incomplete statements):
  premium20, premium30  log RV_h - log(ordinary-day forecast): the post-release volatility the price
                        model did not expect (ordinary-day model: clock time + pre-release volatility,
                        fitted on non-release days up to the last training day)
  ret30                 signed 30-minute close-to-close return, bp (secondary)
  ctx_*                 price context known at the decision time (log pre-release volatility over
                        34 and 12 bars, log 20-session volatility, log ordinary-day clock RV30)
  weight                1 / releases sharing the same market instant, within this text cohort
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from data.fed_spx_endpoints import load_endpoint_cohorts
from scripts.build_fed_price_alignment import load_prices, sha256_file
from scripts.run_fed_spx_post_release_vol import (BARS, build_features, daily_vol20, decision_closes, design, fit_ridge,
                                                  ordinary_windows, predict_ridge, rv_from_closes)

EXCLUDED = {"stmt_20081029a", "stmt_20140430a"}  # incomplete extracted statements (dataset README)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True)
    parser.add_argument("--fed-dir", required=True, help="Fed train.jsonl / val.jsonl; only event ids are read, test.jsonl is never opened")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ids = {}
    for split in ("train", "val"):
        for line in (Path(args.fed_dir) / f"{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["split"] != split:
                raise ValueError("Unexpected split")
            if r["event_id"] not in EXCLUDED:
                ids[r["event_id"]] = split

    cohorts, audit = load_endpoint_cohorts(args.prices)
    bars, _ = load_prices(args.prices)
    d20 = daily_vol20(bars)
    event_days = pd.DatetimeIndex(pd.concat([pd.to_datetime(c.rows.market_et) for c in cohorts.values()]).dt.normalize().unique())
    last_train = pd.to_datetime(cohorts["train"].rows.market_et).dt.normalize().max()
    ordinary = ordinary_windows(bars, event_days, last_train)
    ordinary["d20"] = np.log(d20.reindex(ordinary.day).to_numpy())
    ordinary = ordinary.dropna(subset=["d20"])
    ordinary = ordinary.loc[(ordinary.rv20 > 0) & (ordinary.rv30 > 0)]
    clock_table = ordinary.groupby("clock")[[f"rv{h}" for h in BARS]].median()
    o_base = {k: ordinary[k].to_numpy() for k in ("p35", "p12", "d20")}

    frames = []
    for split, cohort in cohorts.items():
        closes = decision_closes(bars, cohort.rows.origin_et)
        seasonal, base, _ = build_features(cohort, bars, clock_table, d20)
        frame = cohort.rows[["event_id", "event_type", "market_et"]].copy()
        frame["split"] = split
        frame["date"] = pd.to_datetime(frame.market_et).dt.strftime("%Y-%m-%d")
        frame["ret30"] = cohort.returns[:, 1]
        frame["ctx_p35"], frame["ctx_p12"], frame["ctx_d20"] = base["p35"], base["p12"], base["d20"]
        frame["ctx_clock"] = np.log(seasonal[30])
        for h, nb in BARS.items():
            o_seasonal = np.log(clock_table[f"rv{h}"].reindex(ordinary.clock).to_numpy())
            model = fit_ridge(design("clock+pre", o_seasonal, o_base, None), np.log(ordinary[f"rv{h}"].to_numpy()), np.ones(len(ordinary)))
            expected = predict_ridge(design("clock+pre", np.log(seasonal[h]), base, None), model)
            frame[f"premium{h}"] = np.log(rv_from_closes(closes, nb)) - expected
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table = table.loc[table.event_id.isin(ids)].copy()
    if len(table) != len(ids) or (table.event_id.map(ids) != table.split).any():
        raise ValueError("Text and price cohorts disagree")
    table["weight"] = 1.0 / table.groupby("market_et")["event_id"].transform("size")
    table = table.sort_values("event_id").reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.split.value_counts().to_dict(), "sha256", sha256_file(args.out))
    print(table[["premium20", "premium30", "ret30"]].describe().round(3))
    print({"inputs_sha256": audit["input_sha256"]})


if __name__ == "__main__":
    main()
