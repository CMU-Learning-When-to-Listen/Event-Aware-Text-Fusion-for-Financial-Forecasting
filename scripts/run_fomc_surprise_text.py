#!/usr/bin/env python3
"""FOMC statement/minutes text vs the market-measured monetary policy surprise (exploratory; train + validation only).

Data. Events: `fomc_statement` and `fomc_minutes` releases of `FED-PXTX-ALL-REL5-v2` (train 114, validation 29; the two
excluded statements stay excluded; test never read). Surprise `mps` (bp): SF Fed USMPD surprises of Acosta et al. (2025)
(`mps.csv` STMT for statements, `mps_minutes.csv` MIN for minutes; first principal component of 30-minute money-market
futures changes, -10 to +20 minutes around the release, scaled to the one-year yield). Rows after the last validation
date (2021-08-18) are dropped on read. The surprise uses prices up to 20 minutes after the release, i.e. after the
cohort's decision time; it is used only as a target (part 1) or as an explanatory control (part 2), never as an input
to a forecast.

Text descriptors (no price label; RoBERTa-large stance classifier fine-tuned on public FOMC sentences, averaged over
three seeds; label order assumed 0 dovish, 1 hawkish, 2 neutral): `tone` = mean P(hawkish) - mean P(dovish), `net` =
hawkish share - dovish share of sentences, `neutral` = mean P(neutral), `d_tone`, `d_net` = change against the previous
release of the same type (earlier public text). Frozen RoBERTa-large document embeddings for the secondary arms.

Part 1, can the text predict the surprise? (sign hypothesis: more hawkish change -> positive surprise)
  Primary 1a  Pearson correlation of `d_tone` with `mps` on all 143 events (no fitting); bootstrap 95% interval.
  Primary 1b  OLS of `mps` on [type, stance block (5 descriptors)], all 143 events, HC3 Wald test of the stance block.
  Secondary   out-of-sample: ridge fitted on train, scored once on validation (stance block; PCA of embeddings with
              k by CV), against the per-type train mean; permuted-text control.
Part 2, does the text explain the S&P 500 post-release volatility premium beyond the rate surprise?
  Target: mean of `premium20`, `premium30`. Base: type + four pre-release price-context columns.
  Primary 2   OLS on all 143 events: [base, |mps|, mps] vs [base, |mps|, mps, stance block], HC3 Wald test of the stance
              block. Reported alongside: Wald test of [|mps|, mps] given base (sanity: rate surprises should move volatility).
  Secondary   out-of-sample ridge (train fit, validation once) for base, +surprise, +surprise+stance, +stance.
Two primary families; a claim needs p < 0.025 (Bonferroni over the two parts) and the expected sign where one is stated.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

VAL_END = pd.Timestamp("2021-08-18")
CTX = ["ctx_p35", "ctx_p12", "ctx_d20", "ctx_clock"]
STANCE = ["tone", "net", "neutral", "d_tone", "d_net"]
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def load(args):
    t = pd.read_csv(args.targets, parse_dates=["market_et", "date"])
    t = t[t.split.isin(["train", "val"]) & t.event_type.isin(["fomc_statement", "fomc_minutes"])].copy()
    stmt = pd.read_csv(Path(args.mps_dir) / "mps.csv", parse_dates=["Date"])
    mins = pd.read_csv(Path(args.mps_dir) / "mps_minutes.csv", parse_dates=["Date"])
    stmt, mins = stmt[stmt.Date <= VAL_END].set_index("Date").STMT, mins[mins.Date <= VAL_END].set_index("Date").MIN
    t["mps"] = [100 * (stmt.get(d) if e == "fomc_statement" else mins.get(d)) for e, d in zip(t.event_type, t.date.dt.normalize())]
    if t.mps.isna().any():
        raise ValueError("Unmatched surprise")
    z = np.load(args.features)
    meta = pd.read_csv(args.meta)
    pos = pd.Series(np.arange(len(meta)), index=meta.event_id).loc[t.event_id].to_numpy()
    st = np.mean([z[f"tuned_stats_seed{s}"] for s in (0, 1, 2)], axis=0)[pos]
    t["tone"], t["net"], t["neutral"] = st[:, 1] - st[:, 0], st[:, 7] - st[:, 6], st[:, 2]
    t = t.sort_values("market_et").reset_index(drop=True)
    for c in ("tone", "net"):
        prev = t.groupby("event_type")[c].shift(1)
        t[f"d_{c}"] = (t[c] - prev).fillna(0.0)
    emb = z["frozen_emb"][pd.Series(np.arange(len(meta)), index=meta.event_id).loc[t.event_id].to_numpy()].astype(float)
    t["y_prem"] = t[["premium20", "premium30"]].mean(1)
    t["abs_mps"] = t.mps.abs()
    t["is_stmt"] = (t.event_type == "fomc_statement").astype(float)
    return t, emb


def ols_wald(y, x_base, x_test):
    """HC3 Wald test that the coefficients of x_test are zero in OLS of y on [1, x_base, x_test]."""
    x = np.column_stack([np.ones(len(y)), x_base, x_test])
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    e = y - x @ beta
    h = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
    meat = x.T @ (x * (e / (1 - h))[:, None] ** 2)
    v = xtx_inv @ meat @ xtx_inv
    k = x_test.shape[1]
    idx = np.arange(x.shape[1] - k, x.shape[1])
    b, vb = beta[idx], v[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(vb, b))
    r2_full = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    xr = x[:, : x.shape[1] - k]
    er = y - xr @ np.linalg.lstsq(xr, y, rcond=None)[0]
    r2_red = 1 - (er ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"wald": w, "df": k, "p": float(stats.chi2.sf(w, k)), "coef": b.tolist(), "se": np.sqrt(np.diag(vb)).tolist(),
            "r2_reduced": float(r2_red), "r2_full": float(r2_full), "n": int(len(y))}


def ridge(x, y, alpha):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    z = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    pen = alpha * np.eye(z.shape[1])
    pen[0, 0] = 0
    b = np.linalg.solve(z.T @ z + pen, z.T @ y)
    return lambda xn: np.column_stack([np.ones(len(xn)), (xn - mu) / sd]) @ b


def cv_ridge(x, y, folds=5, seed=0):
    f = np.random.default_rng(seed).permutation(len(y)) % folds
    errs = {a: sum(float(((y[f == k] - ridge(x[f != k], y[f != k], a)(x[f == k])) ** 2).sum()) for k in range(folds)) for a in ALPHAS}
    return min(errs, key=errs.get)


def boot_mean(v, reps=5000, seed=0):
    idx = np.random.default_rng(seed).integers(len(v), size=(reps, len(v)))
    return [float(np.quantile(v[idx].mean(1), 0.025)), float(np.quantile(v[idx].mean(1), 0.975))]


def oos(t, emb, y_col, base_cols, add_sets, shuffles=200):
    tr, va = np.flatnonzero(t.split == "train"), np.flatnonzero(t.split == "val")
    y = t[y_col].to_numpy(float)
    out = {}
    xb = t[base_cols].to_numpy(float)
    ab = cv_ridge(xb[tr], y[tr])
    eb = (y[va] - ridge(xb[tr], y[tr], ab)(xb[va])) ** 2
    out["base"] = {"val_mse": float(eb.mean()), "alpha": ab}
    for name, extra in add_sets.items():
        x = np.column_stack([xb, extra])
        a = cv_ridge(x[tr], y[tr])
        pred = ridge(x[tr], y[tr], a)(x[va])
        gain = eb - (y[va] - pred) ** 2
        rng = np.random.default_rng(3)
        ctrl = []
        for _ in range(shuffles):
            xs = x.copy()
            for ty in t.event_type.unique():
                m = tr[t.event_type.to_numpy()[tr] == ty]
                xs[m, xb.shape[1]:] = x[rng.permutation(m), xb.shape[1]:]
            ctrl.append(float((eb - (y[va] - ridge(xs[tr], y[tr], a)(x[va])) ** 2).mean()))
        out[name] = {"alpha": a, "gain": float(gain.mean()), "interval": boot_mean(gain), "share_of_base_mse": float(gain.mean() / eb.mean()),
                     "corr_pred_actual": float(np.corrcoef(pred, y[va])[0, 1]), "control_mean": float(np.mean(ctrl)),
                     "control_p95": float(np.percentile(ctrl, 95))}
    return out


def pca_scores(emb, tr, k):
    mu = emb[tr].mean(0)
    _, _, vt = np.linalg.svd(emb[tr] - mu, full_matrices=False)
    return (emb - mu) @ vt[:k].T


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", required=True, help="fed_resid/targets.csv")
    p.add_argument("--features", required=True, help="fed_text_features/doc_features.npz")
    p.add_argument("--meta", required=True, help="fed_text_features/doc_meta.csv")
    p.add_argument("--mps-dir", required=True, help="unzipped SF Fed monetary-policy-surprises.zip")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    t, emb = load(args)
    tr = np.flatnonzero(t.split == "train")
    res = {"events": {"train": int((t.split == "train").sum()), "val": int((t.split == "val").sum()),
                      "statements": int(t.is_stmt.sum()), "minutes": int((1 - t.is_stmt).sum())},
           "mps_bp_sd_by_type": t.groupby("event_type").mps.std().to_dict(), "test_rows_read": 0}

    # Part 1
    y = t.mps.to_numpy()
    r = np.corrcoef(t.d_tone, y)[0, 1]
    idx = np.random.default_rng(1).integers(len(y), size=(5000, len(y)))
    rb = [np.corrcoef(t.d_tone.to_numpy()[i], y[i])[0, 1] for i in idx]
    res["part1_primary_a_corr_dtone_mps"] = {"r": float(r), "interval": [float(np.quantile(rb, .025)), float(np.quantile(rb, .975))],
                                             "p_two_sided": float(stats.pearsonr(t.d_tone, y)[1]),
                                             "by_type": {ty: float(np.corrcoef(g.d_tone, g.mps)[0, 1]) for ty, g in t.groupby("event_type")}}
    res["part1_primary_b_wald_stance"] = ols_wald(y, t[["is_stmt"]].to_numpy(), t[STANCE].to_numpy())
    pcs = {k: pca_scores(emb, tr, k) for k in (4, 16)}
    res["part1_secondary_oos"] = oos(t, emb, "mps", ["is_stmt"], {"stance": t[STANCE].to_numpy(), "emb_pca4": pcs[4], "emb_pca16": pcs[16]})

    # Part 2
    yp = t.y_prem.to_numpy()
    base = t[["is_stmt"] + CTX].to_numpy()
    surp = t[["abs_mps", "mps"]].to_numpy()
    res["part2_sanity_wald_surprise_given_base"] = ols_wald(yp, base, surp)
    res["part2_primary_wald_stance_given_base_surprise"] = ols_wald(yp, np.column_stack([base, surp]), t[STANCE].to_numpy())
    res["part2_reference_wald_stance_given_base"] = ols_wald(yp, base, t[STANCE].to_numpy())
    res["part2_secondary_oos"] = oos(t, emb, "y_prem", ["is_stmt"] + CTX,
                                     {"surprise": surp, "surprise+stance": np.column_stack([surp, t[STANCE].to_numpy()]), "stance": t[STANCE].to_numpy()})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
