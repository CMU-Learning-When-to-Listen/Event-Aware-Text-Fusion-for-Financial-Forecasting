#!/usr/bin/env python3
"""Zero-shot LLM direction scores on Fed documents vs the signed 30-minute S&P 500 return (descriptive sanity check).

Scores from `label_camef_direction.py` (Qwen2.5-7B base, plain prompt, first 350 words) for the Fed train and validation
documents of `FED-PXTX-ALL-REL5-v2` (the reserved test file is never opened). Target: `ret30` (signed 30-minute return in bp
from `build_fed_text_residual_targets.py`), standardised by the training deviation and winsorised at +-5.
Base: ridge on event-type dummies and the four pre-release price-context columns; text arm adds the 7 scores (4 scores and
three score x surprise products). Validation scored once; interval: 10-date block bootstrap of the paired squared-error
reduction. Also rank correlations on validation. Descriptive: N = 149 validation documents leaves little power.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_camef_daily_embedding_panel import ALPHAS, cv_choice, ridge_fit  # noqa: E402

ROOT = Path("/Users/a971071/Desktop/project")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "camef_nextrv/fed_direction_base.npz"))
    ap.add_argument("--targets", default=str(ROOT / "fed_resid/targets.csv"))
    ap.add_argument("--out", default=str(ROOT / "11785-GS-Fuse-person2/results/fed-direction-labels-v1/metrics.json"))
    args = ap.parse_args()
    z = np.load(args.scores, allow_pickle=True)
    sc = pd.DataFrame(z["score"], index=z["event_id"], columns=list(z["keys"]))
    t = pd.read_csv(args.targets, parse_dates=["date"])
    t = t[t.event_id.isin(sc.index)].sort_values("date").reset_index(drop=True)
    S = sc.loc[t.event_id].values
    feat = np.column_stack([S, S[:, :3] * S[:, 3:4]])
    types = pd.get_dummies(t.event_type).values.astype(float)
    ctx = t[["ctx_p35", "ctx_p12", "ctx_d20", "ctx_clock"]].values
    X = np.column_stack([types, ctx])
    tr = (t.split == "train").values
    va = (t.split == "val").values
    y = t.ret30.values
    sd = y[tr].std()
    y = np.clip(y / sd, -5, 5)
    a = cv_choice(ridge_fit, ALPHAS, X[tr], y[tr], 1)
    base = ridge_fit(X[tr], y[tr], a)
    rt = y[tr] - base(X[tr])
    a2 = cv_choice(ridge_fit, ALPHAS, feat[tr], rt, 1)
    txt = ridge_fit(feat[tr], rt, a2)
    e0 = (y[va] - base(X[va])) ** 2
    e1 = (y[va] - base(X[va]) - txt(feat[va])) ** 2
    diff = e0 - e1
    dates = t.date[va].dt.normalize().values
    ud = np.unique(dates)
    rng = np.random.default_rng(0)
    blocks = [ud[i : i + 10] for i in range(0, len(ud), 10)]
    means = []
    for _ in range(2000):
        pick = rng.integers(len(blocks), size=len(blocks))
        sel = np.concatenate([blocks[i] for i in pick])
        idx = np.concatenate([np.where(dates == d)[0] for d in sel])
        means.append(diff[idx].mean())
    lo, hi = np.quantile(means, [0.025, 0.975])
    res = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "alpha_base": a, "alpha_text": a2,
           "gain_rel": float(diff.mean() / e0.mean()), "gain": float(diff.mean()), "ci95": [float(lo), float(hi)],
           "spearman_val": {k: float(spearmanr(S[va, i], t.ret30.values[va])[0]) for i, k in enumerate(["eq", "yld", "vol", "surp"])},
           "spearman_train": {k: float(spearmanr(S[tr, i], t.ret30.values[tr])[0]) for i, k in enumerate(["eq", "yld", "vol", "surp"])},
           "score_mean_by_type": {k: v for k, v in pd.DataFrame(S[:, :2], columns=["eq", "yld"]).groupby(t.event_type.values).mean().round(3).to_dict("index").items()},
           "test_rows_read": 0}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
