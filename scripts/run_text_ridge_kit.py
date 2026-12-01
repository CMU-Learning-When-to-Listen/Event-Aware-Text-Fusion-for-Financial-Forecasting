#!/usr/bin/env python3
"""Pre-registered text-signal check (ridge on frozen embeddings), cohort-agnostic. Train fit, validation score.

This is the generic form of `run_camef_text_vol.py` (kept unchanged for the CAMEF record). Inputs:
  --targets     CSV with event_id, split (train/val; any test rows are dropped and never scored), a date column, an event
                type column, the target column, optional context columns, optional weight column
  --embeddings  NPZ with `event_id` and one or more 2-D arrays (one row per event); every 2-D array is one encoder
  --target-col  e.g. `surprise` (actual minus expected); --ctx-cols price-context columns that go into `base`
The design, controls and decision rule are those of `docs/experiments/TEXT_SIGNAL_RETEST_PREREG.md`.

Original docstring (CAMEF):
Do CAMEF event summaries predict the next-session volatility surprise? (train fit, validation score)

Cohort `CAMEF-C1DS-NEXTRV-v1` (exploratory, not team-certified): train/validation events of the date-screened C1
manifest, target `surprise = log RV_{t+1} - HAR forecast` (see `build_camef_daily_vol_targets.py`). Test events are
never opened. Reference `base`: event-type dummies + the three price-context terms (log RV_t, log 5- and 22-session
mean RV). Feature sets add, on top of `base`: `surface` (log words), `roberta` / `qwen` (PCA of frozen document
embeddings fitted on train). Controls: embeddings permuted within event type among train rows (200 draws).
Ridge alpha and PCA size by date-blocked 5-fold CV on train; validation scored once. Weights 1/events that date;
paired 10-date block bootstrap of the squared-error gain over `base`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
KS = (8, 32, 128)
BLOCK = 10
REPS = 2000


def ridge(x, y, w, alpha):
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-8] = 1.0
    z1 = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    pen = alpha * np.eye(z1.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(z1.T @ (z1 * w[:, None]) + pen, z1.T @ (w * y))
    return lambda xn: np.column_stack([np.ones(len(xn)), (xn - mean) / scale]) @ beta


def block_ci(gain, dates, w, seed=0):
    days, inv = np.unique(dates, return_inverse=True)
    dw, dg = np.bincount(inv, weights=w), np.bincount(inv, weights=w * gain)
    rng = np.random.default_rng(seed)
    nblk = int(np.ceil(len(days) / BLOCK))
    start = rng.integers(len(days), size=(REPS, nblk))
    chosen = ((start[..., None] + np.arange(BLOCK)) % len(days)).reshape(REPS, -1)[:, :len(days)]
    draws = dg[chosen].sum(1) / dw[chosen].sum(1)
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def projections(e, fit, k_max=max(KS)):
    """PCA fitted on rows `fit` (randomized, fixed seed); returns the top-k_max scores for all rows."""
    from sklearn.decomposition import PCA
    model = PCA(n_components=k_max, svd_solver="randomized", random_state=0).fit(e[fit])
    return model.transform(e)


def cv_choose(design, ks, y, w, tr, folds, cache=None):
    """Pick (k, alpha) by date-blocked CV on train; design(k, f) -> matrix for all rows (f = held-out fold)."""
    best, err_best = None, np.inf
    for k in ks:
        for alpha in ALPHAS:
            err = 0.0
            for f in range(5):
                fit, ho = tr[folds != f], tr[folds == f]
                x = design(k, f)
                pred = ridge(x[fit], y[fit], w[fit], alpha)(x[ho])
                err += float(np.sum(w[ho] * (y[ho] - pred) ** 2))
            if err < err_best:
                best, err_best = (k, alpha), err
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shuffles", type=int, default=100)
    parser.add_argument("--target-col", required=True)
    parser.add_argument("--ctx-cols", default="", help="comma-separated price-context columns for `base`")
    parser.add_argument("--date-col", default="date")
    parser.add_argument("--type-col", default="event_type")
    parser.add_argument("--weight-col", default="", help="optional weight column; default 1 / events on the same date")
    parser.add_argument("--label", default="target")
    args = parser.parse_args()
    t = pd.read_csv(args.targets)
    t = t[t.split.isin(["train", "val"])].reset_index(drop=True)  # anything else (e.g. test) is dropped
    cols = (args.target_col, [c for c in args.ctx_cols.split(",") if c])
    keep = t[cols[0]].notna().to_numpy()
    z = np.load(args.embeddings)
    order = pd.Series(np.arange(len(z["event_id"])), index=z["event_id"].astype(str))
    pos = order.loc[t.event_id.astype(str)].to_numpy()
    names = [k for k in z.files if k != "event_id" and z[k].ndim == 2 and z[k].shape[0] == len(order)]
    emb = {k: z[k][pos].astype(np.float32)[keep] for k in names}
    words = np.log(z["words"][pos].astype(float) + 1)[keep] if "words" in z.files else np.zeros(int(keep.sum()))
    t = t.loc[keep].reset_index(drop=True)
    t["weight"] = t[args.weight_col] if args.weight_col else 1.0 / t.groupby(args.date_col)["event_id"].transform("size")
    y, w = t[cols[0]].to_numpy(), t.weight.to_numpy()
    dates = t[args.date_col].to_numpy()
    tr, va = np.flatnonzero(t.split == "train"), np.flatnonzero(t.split == "val")
    types = t[args.type_col].to_numpy()
    dummies = np.stack([(types == k).astype(float) for k in sorted(set(types))], axis=1)
    ctx = t[cols[1]].to_numpy(float)
    base = np.hstack([dummies, ctx])
    day_rank = {d: i % 5 for i, d in enumerate(np.random.default_rng(0).permutation(np.unique(dates[tr])))}
    folds = np.array([day_rank[d] for d in dates[tr]])
    folds_all = np.full(len(t), -1)
    folds_all[tr] = folds
    folds_tr = folds_all[tr]

    proj_cache = {}
    for name in emb:
        proj_cache[name] = {f: projections(emb[name], tr[folds_tr != f]) for f in range(5)}
        proj_cache[name]["full"] = projections(emb[name], tr)

    def design_for(name):
        def design(k, f):
            if name == "base":
                return base
            if name == "surface":
                return np.column_stack([base, words])
            return np.column_stack([base, words, proj_cache[name][f][:, :k]])
        return design

    results = {}
    d_base = design_for("base")
    alpha_base = cv_choose(d_base, (0,), y, w, tr, folds_tr)[1]
    pred_base = ridge(base[tr], y[tr], w[tr], alpha_base)(base[va])
    err_base = (y[va] - pred_base) ** 2
    mean_tr = np.average(y[tr], weights=w[tr])
    ref_mse = np.average((y[va] - mean_tr) ** 2, weights=w[va])
    results["base"] = {"mse": float(np.average(err_base, weights=w[va])), "r2_vs_train_mean": float(1 - np.average(err_base, weights=w[va]) / ref_mse), "alpha": alpha_base}
    print(f"base direction accuracy {float(np.average(np.sign(pred_base) == np.sign(y[va]), weights=w[va])):.3f}")
    print(f"train {len(tr)}  val {len(va)}  val dates {len(np.unique(dates[va]))}   base val MSE {results['base']['mse']:.4f}  R2 vs train mean {results['base']['r2_vs_train_mean']:+.3f}", flush=True)
    for name in ("surface", *emb):
        dsg = design_for(name)
        ks = (0,) if name in ("surface",) else KS
        k, alpha = cv_choose(dsg, ks, y, w, tr, folds_tr)
        x = dsg(k, "full")
        pred = ridge(x[tr], y[tr], w[tr], alpha)(x[va])
        err = (y[va] - pred) ** 2
        gain = err_base - err
        ci = block_ci(gain, dates[va], w[va])
        acc = float(np.average(np.sign(pred) == np.sign(y[va]), weights=w[va]))
        row = {"direction_accuracy": acc, "k": k, "alpha": alpha, "mse": float(np.average(err, weights=w[va])), "gain_vs_base": float(np.average(gain, weights=w[va])), "interval_10d": ci}
        if name in emb:
            rng = np.random.default_rng(1)
            gains = []
            for _ in range(args.shuffles):
                perm = np.arange(len(t))
                for ty in set(types):
                    members = tr[types[tr] == ty]
                    perm[members] = rng.permutation(members)
                xs = np.column_stack([base, words, proj_cache[name]["full"][perm][:, :k]])
                ps = ridge(xs[tr], y[tr], w[tr], alpha)(xs[va])
                gains.append(float(np.average(err_base - (y[va] - ps) ** 2, weights=w[va])))
            row["shuffled_train_gain_mean"] = float(np.mean(gains))
            row["shuffled_train_gain_p05_p95"] = [float(np.percentile(gains, 5)), float(np.percentile(gains, 95))]
        results[name] = row
        extra = f"  shuffled mean {row['shuffled_train_gain_mean']:+.4f} 5-95% {np.round(row['shuffled_train_gain_p05_p95'], 4)}" if "shuffled_train_gain_mean" in row else ""
        print(f"  {name:8s} k={k:<4} alpha={alpha:<8g} gain vs base {row['gain_vs_base']:+.4f}  dir-acc {row['direction_accuracy']:.3f}  10d {np.round(ci, 4)}{extra}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{args.label}.json").write_text(json.dumps({"rows": {"train": len(tr), "val": len(va)}, "results": results, "test_rows_read": 0}, indent=2) + "\n")


if __name__ == "__main__":
    main()
