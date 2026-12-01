#!/usr/bin/env python3
"""Rough power guide for the text-signal check (`run_text_ridge_kit.py`): how many independent events are needed.

Simulation (no real data): features x ~ N(0, I_k) stand in for the PCA scores of frozen embeddings; the target is
y = sqrt(r2) * x[:, 0] + sqrt(1 - r2) * noise, i.e. text explains a share `r2` of the residual variance after the price-only
`base` (`base` predicts 0). Ridge alpha is picked on a 25% hold-out of train; validation gain over `base` (squared error) is
tested with a normal 95% interval on the paired difference (events treated as independent, i.e. one event per date).
Power = share of repetitions whose interval lower bound is above zero. Real events cluster on dates and real signal is
spread over many directions, so this is an optimistic guide, not a guarantee.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def one(rng, n_train, n_val, k, r2):
    x = rng.standard_normal((n_train + n_val, k))
    y = np.sqrt(r2) * x[:, 0] + np.sqrt(1 - r2) * rng.standard_normal(n_train + n_val)
    xt, yt, xv, yv = x[:n_train], y[:n_train], x[n_train:], y[n_train:]
    cut = int(0.75 * n_train)
    best, err_best = ALPHAS[-1], np.inf
    for a in ALPHAS:
        beta = np.linalg.solve(xt[:cut].T @ xt[:cut] + a * np.eye(k), xt[:cut].T @ yt[:cut])
        err = np.mean((yt[cut:] - xt[cut:] @ beta) ** 2)
        if err < err_best:
            best, err_best = a, err
    beta = np.linalg.solve(xt.T @ xt + best * np.eye(k), xt.T @ yt)
    gain = yv ** 2 - (yv - xv @ beta) ** 2
    lo = gain.mean() - 1.96 * gain.std(ddof=1) / np.sqrt(len(gain))
    return lo > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reps", type=int, default=400)
    parser.add_argument("--k", type=int, default=32)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    z = 1.96 + 0.8416  # two-sided 5%, 80% power
    print(f"{'r2':>6s} {'n for corr test':>16s} | power of the ridge design (k={args.k}), n_train = n_val = n:")
    for r2 in (0.005, 0.01, 0.02, 0.05):
        corr_n = int(np.ceil((z / np.arctanh(np.sqrt(r2))) ** 2 + 3))
        row = {"r2_share_of_residual_variance": r2, "n_for_80pct_power_correlation_test": corr_n, "ridge_design_power": {}}
        for n in (150, 300, 600, 1200, 2500, 5000):
            row["ridge_design_power"][str(n)] = float(np.mean([one(rng, n, n, args.k, r2) for _ in range(args.reps)]))
        rows.append(row)
        print(f"{r2:6.3f} {corr_n:16d} | " + "  ".join(f"n={n}: {p:.2f}" for n, p in row["ridge_design_power"].items()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"k": args.k, "reps": args.reps, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
