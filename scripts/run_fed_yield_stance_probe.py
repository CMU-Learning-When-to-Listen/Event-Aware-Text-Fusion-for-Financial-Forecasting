#!/usr/bin/env python3
"""Pre-specified probe: does the stance score of a Fed release relate to the 5-year yield reaction? (train+val only)

Yield reaction dy30 (bp) = Close of the `USGG5YR` 5-minute bar starting 25 minutes after the release's bar minus the
Close of the bar that ends at the release's bar start (window: just before release to 30 minutes after).
Two features fixed in advance: `tone` = mean(p_hawkish - p_dovish) over the release's sentences (stance extractor
RoBERTa-large fine-tuned on public FOMC sentences, mean of 3 seeds; label order 0 dovish, 1 hawkish assumed) and
`tone - previous` (tone minus that of the previous release of the same type). Groups: FOMC statements, FOMC minutes.
Spearman rank correlation with a 5,000-draw permutation p-value; 4 tests, no correction, no model fitted, no test rows.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, help="targets.csv of the Fed residual reader (event_id, event_type, market_et, split)")
    parser.add_argument("--features", required=True, help="doc_meta.csv + doc_features.npz from score_fed_text_stance.py")
    parser.add_argument("--yield-csv", required=True, help="GS-FUSE/data/series/USGG5YR.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    t = pd.read_csv(args.targets)
    y = pd.read_csv(args.yield_csv, usecols=["date", "Close"], parse_dates=["date"]).set_index("date").Close
    y = y[~y.index.duplicated()]
    rel = pd.to_datetime(t.market_et.str.slice(0, 19))
    floor = rel.dt.floor("5min")
    t["dy30"] = (y.reindex(floor + pd.Timedelta(minutes=25)).to_numpy() - y.reindex(floor - pd.Timedelta(minutes=5)).to_numpy()) * 100
    t["rel"] = rel
    meta = pd.read_csv(Path(args.features) / "doc_meta.csv")
    z = np.load(Path(args.features) / "doc_features.npz")
    seeds = sorted({k.split("seed")[1] for k in z.files if k.startswith("tuned_stats_seed")})
    stats = np.mean([z[f"tuned_stats_seed{s}"] for s in seeds], axis=0)
    meta["tone"] = stats[:, 1] - stats[:, 0]
    t = t.merge(meta[["event_id", "tone"]], on="event_id")
    rng = np.random.default_rng(0)
    result = {"coverage": {s: {"rows": int((t.split == s).sum()), "with_yield": int(t.loc[t.split == s, "dy30"].notna().sum())} for s in ("train", "val")},
              "tests": {}}
    for ty in ("fomc_statement", "fomc_minutes"):
        d = t[t.event_type == ty].sort_values("rel").copy()
        d["tone_change"] = d.tone.diff()
        d = d.dropna(subset=["dy30"])
        info = {"n": int(len(d)), "train": int((d.split == "train").sum()), "val": int((d.split == "val").sum()),
                "mean_abs_dy30_bp": float(d.dy30.abs().mean())}
        for col in ("tone", "tone_change"):
            dd = d.dropna(subset=[col])
            r = float(spearmanr(dd[col], dd.dy30)[0])
            perm = np.array([spearmanr(dd[col], rng.permutation(dd.dy30.to_numpy()))[0] for _ in range(5000)])
            info[col] = {"n": int(len(dd)), "spearman": r, "perm_p": float(np.mean(np.abs(perm) >= abs(r)))}
        result["tests"][ty] = info
        print(ty, json.dumps(info))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
