#!/usr/bin/env python3
"""Planted-signal recovery test for the residual text reader (GPU box; train/validation only, test never read).

Question. The CAMEF/Fed nulls say the reader found nothing. Could it have found something? Here a known text
signal is added to the targets of an existing work dir (`targets.csv` + `sentence_states.npz`):

    y'_h = y_h + c_h * s_h(text),    s_h = whitened top-K principal components of the mean frozen sentence
                                      embedding of the document, projected on a random unit direction u_h
                                      (fitted on train documents only; different direction per head).

c_h is set so that the planted component explains a fraction `--frac` f of the NEW within-type residual variance
(of train): var(c s) = f / (1 - f) * var(y - b[type]). f = 0 reproduces the targets (control for the pipeline).
The signal is linear in the frozen embedding, spread over K directions, with zero mean; it is the easy case, so the
recovery rate is an upper bound on what the reader can see in real text.

Outputs in `--out-dir`: `targets.csv` (planted targets), symlink to the states, `plant_info.json` (realised
variance shares on train and validation, and the ridge reference on the same document vectors, which fits the
residual on PCA-64 scores with date-blocked CV on train and scores validation once).
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_fed_text_residual as rr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--frac", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--target-cols", default="premium20,premium30")
    args = p.parse_args()
    cols = args.target_cols.split(",")
    rr.TARGET_COLS = cols
    data = rr.load_data(args.work_dir)
    t, tr, va = data["table"].copy(), data["tr"], data["va"]
    states = data["states"]
    fe = states["frozen"].astype(np.float32)
    doc = np.stack([fe[s:e].mean(0) for s, e in zip(data["starts"], data["ends"])])
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)
    mu = doc[tr].mean(0)
    u_, s_, vt = np.linalg.svd(doc[tr] - mu, full_matrices=False)
    scores = (doc - mu) @ vt[: max(args.k, 64)].T
    rng = np.random.default_rng(10_000 + args.seed)
    w, y, base = data["w"], data["y"], data["base"]
    planted = np.zeros_like(y)
    for h in range(len(cols)):
        z = scores[:, : args.k] / scores[tr, : args.k].std(0)
        d = rng.normal(size=args.k)
        sig = z @ (d / np.linalg.norm(d))
        sig = (sig - np.average(sig[tr], weights=w[tr])) / np.sqrt(np.average((sig[tr] - np.average(sig[tr], weights=w[tr])) ** 2, weights=w[tr]))
        resid_var = np.average((y[tr, h] - base[tr, h]) ** 2, weights=w[tr])
        c = math.sqrt(args.frac / (1 - args.frac) * resid_var) if args.frac > 0 else 0.0
        planted[:, h] = c * sig
    for h, col in enumerate(cols):
        t[col] = y[:, h] + planted[:, h]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "targets.csv", index=False)
    link = out / "sentence_states.npz"
    if not link.exists():
        link.symlink_to((Path(args.work_dir) / "sentence_states.npz").resolve())

    # realised shares and ridge reference on the planted targets (same baseline recipe as the reader)
    rr.TARGET_COLS = cols
    new = rr.load_data(str(out))
    r_new = new["r"]
    share = {sp: [float(np.average(planted[idx, h] ** 2, weights=w[idx]) / np.average(r_new[idx, h] ** 2, weights=w[idx]))
                  for h in range(len(cols))] for sp, idx in (("train", tr), ("val", va))}
    from sklearn.linear_model import Ridge
    x = scores[:, :64] / scores[tr, :64].std(0)
    folds = rr.date_folds(new["dates"], tr, 5, 0)
    best, best_err = None, np.inf
    for alpha in (1, 10, 100, 1000, 10000):
        err = 0.0
        for k in range(5):
            fit, ho = tr[folds != k], tr[folds == k]
            m = Ridge(alpha=alpha).fit(x[fit], r_new[fit], sample_weight=w[fit])
            err += float((w[ho][:, None] * (r_new[ho] - m.predict(x[ho])) ** 2).sum())
        if err < best_err:
            best, best_err = alpha, err
    m = Ridge(alpha=best).fit(x[tr], r_new[tr], sample_weight=w[tr])
    g = m.predict(x[va])
    gain = r_new[va] ** 2 - (r_new[va] - g) ** 2
    cols_g = np.column_stack([gain, gain.mean(1)])
    ci = rr.block_bootstrap(cols_g, new["dates"][va], w[va])
    info = {"frac": args.frac, "seed": args.seed, "k": args.k, "train_events": int(len(tr)), "val_events": int(len(va)),
            "planted_share_of_residual_variance": share, "ridge_alpha": best,
            "ridge_val_gain_avg": float(np.average(gain.mean(1), weights=w[va])), "ridge_val_interval_10d": ci[2],
            "val_baseline_mse": float(np.average((r_new[va] ** 2).mean(1), weights=w[va])), "test_rows_read": 0}
    (out / "plant_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
