#!/usr/bin/env python3
"""Does text add anything to the post-release volatility forecast? (train fit, validation score)

Target ("surprise"): premium_h = log RV_h(release) - log forecast of the ordinary-day model from
clock time and pre-release volatility (the same no-text baseline as `run_fed_spx_post_release_vol.py`),
h = 20 and 30 minutes. Secondary targets: log |return_30| and the signed 30-minute return.
Rows: FED-PXTX-ALL-REL5-v2 releases (train 171 after the two incomplete statements, validation 149).

Feature sets (all from text available before the release; nothing is fitted on validation):
  type            event-type dummies (the no-text baseline)
  surface         + log words, log sentences, novelty vs the previous release of the same type (TF-IDF)
  stance          + tuned RoBERTa-large stance aggregates (net hawk-dove, neutral share, extremes),
                  change vs the previous same-type release, and stance x novelty (after Doh-Song-Yang)
  frozen_emb      + PCA(k) of frozen RoBERTa-large document embeddings (PCA fitted on train)
  tuned_emb       + PCA(k) of the stance-tuned embeddings
  stance_shuffled control: stance features permuted among train rows of the same type (200 draws)
Ridge strength is chosen by date-blocked CV on train only; validation is scored once.
Test rows are never read.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from data.fed_spx_endpoints import load_endpoint_cohorts
from scripts.build_fed_price_alignment import load_prices
from scripts.run_fed_spx_post_release_vol import (BARS, TYPES, build_features, daily_vol20, decision_closes, design,
                                                  fit_ridge, ordinary_windows, predict_ridge, rv_from_closes)
import scripts.run_fed_spx_post_release_vol as vol
from scripts.score_fed_spx_paired import BOOTSTRAP, bootstrap_gain

EXCLUDED = {"stmt_20081029a", "stmt_20140430a"}
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
PCA_K = 8


def ordinary_targets(args):
    """Premium targets for every price-cohort row (train fitted on ordinary days up to the last train day)."""
    cohorts, _ = load_endpoint_cohorts(args.prices)
    bars, _ = load_prices(args.prices)
    d20 = daily_vol20(bars)
    event_days = pd.DatetimeIndex(pd.concat([pd.to_datetime(c.rows.market_et) for c in cohorts.values()]).dt.normalize().unique())
    last_train = pd.to_datetime(cohorts["train"].rows.market_et).dt.normalize().max()
    ordinary = ordinary_windows(bars, event_days, last_train)
    ordinary["d20"] = np.log(d20.reindex(ordinary.day).to_numpy())
    ordinary = ordinary.dropna(subset=["d20"])
    ordinary = ordinary.loc[(ordinary.rv20 > 0) & (ordinary.rv30 > 0)]
    clock_table = ordinary.groupby("clock")[[f"rv{h}" for h in BARS]].median()
    frames = []
    for split, cohort in cohorts.items():
        closes = decision_closes(bars, cohort.rows.origin_et)
        seasonal, base, _ = build_features(cohort, bars, clock_table, d20)
        frame = cohort.rows[["event_id", "event_type", "market_et"]].copy()
        frame["split"] = split
        frame["weight"] = cohort.weights
        frame["date"] = pd.to_datetime(frame.market_et).dt.strftime("%Y-%m-%d")
        frame["ret30"] = cohort.returns[:, 1]
        for h, nb in BARS.items():
            o_seasonal = np.log(clock_table[f"rv{h}"].reindex(ordinary.clock).to_numpy())
            o_base = {k: ordinary[k].to_numpy() for k in ("p35", "p12", "d20")}
            model = fit_ridge(design("clock+pre", o_seasonal, o_base, None), np.log(ordinary[f"rv{h}"].to_numpy()), np.ones(len(ordinary)))
            forecast = predict_ridge(design("clock+pre", np.log(seasonal[h]), base, None), model)
            frame[f"premium{h}"] = np.log(rv_from_closes(closes, nb)) - forecast
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_text(args, targets):
    meta = pd.read_csv(Path(args.features) / "doc_meta.csv")
    arrays = np.load(Path(args.features) / "doc_features.npz")
    if not (meta.event_id.is_unique and set(meta.event_id) <= set(targets.event_id)):
        raise ValueError("Feature rows do not match the price cohort")
    seeds = sorted({k.split("seed")[1] for k in arrays.files if k.startswith("tuned_stats_seed")})
    stats = np.mean([arrays[f"tuned_stats_seed{s}"] for s in seeds], axis=0)
    tuned = np.mean([arrays[f"tuned_emb_seed{s}"] for s in seeds], axis=0)
    return meta, stats, tuned, arrays["frozen_emb"]


def surface_features(meta, texts):
    """Log length, and TF-IDF novelty vs the previous release of the same type (chronological, train+val only)."""
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2).fit_transform(texts)
    novelty = np.full(len(meta), np.nan)
    prev = np.full(len(meta), -1)
    for _, group in meta.groupby("event_type"):
        order = group.sort_values("market_et").index.to_numpy()
        for a, b in zip(order[:-1], order[1:]):
            novelty[b] = 1 - float(tfidf[a].multiply(tfidf[b]).sum())
            prev[b] = a
    return novelty, prev


def with_previous(x, prev, fill):
    out = np.where(prev >= 0, x - x[np.maximum(prev, 0)], fill)
    return out


def ridge_cv_alpha(x, y, w, dates):
    """Pick ridge alpha by 5-fold CV over blocks of dates, train rows only."""
    blocks = pd.factorize(dates)[0] % 5
    best, best_err = None, np.inf
    for alpha in ALPHAS:
        vol.RIDGE_ALPHA = alpha
        err = 0.0
        for k in range(5):
            tr, te = blocks != k, blocks == k
            if te.sum() == 0:
                continue
            m = fit_ridge(x[tr], y[tr], w[tr])
            err += float(np.sum(w[te] * (y[te] - predict_ridge(x[te], m)) ** 2))
        if err < best_err:
            best, best_err = alpha, err
    return best


def fit_predict(x_tr, y_tr, w_tr, d_tr, x_va):
    alpha = ridge_cv_alpha(x_tr, y_tr, w_tr, d_tr)
    vol.RIDGE_ALPHA = alpha
    return predict_ridge(x_va, fit_ridge(x_tr, y_tr, w_tr)), alpha


def pca_fit(train_x, k):
    mean = train_x.mean(0)
    _, _, vt = np.linalg.svd(train_x - mean, full_matrices=False)
    return mean, vt[:k].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", required=True)
    parser.add_argument("--features", required=True, help="dir with doc_meta.csv, doc_features.npz from score_fed_text_stance.py")
    parser.add_argument("--fed-dir", required=True, help="dir with Fed train.jsonl / val.jsonl (test.jsonl is never opened)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shuffles", type=int, default=200)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    targets = ordinary_targets(args)
    meta, stats, tuned, frozen = load_text(args, targets)
    texts = {}
    for split in ("train", "val"):
        for line in (Path(args.fed_dir) / f"{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            texts[r["event_id"]] = r["model_text"]
    meta = meta.merge(targets[["event_id", "market_et"]], on="event_id", how="left")
    novelty, prev = surface_features(meta, [texts[e] for e in meta.event_id])
    train_mask = (meta.split == "train").to_numpy()
    novelty = np.where(np.isnan(novelty), np.nanmedian(novelty[train_mask]), novelty)

    net = stats[:, 1] - stats[:, 0]
    neutral, max_hawk, max_dove = stats[:, 2], stats[:, 4], stats[:, 3]
    net_change = with_previous(net, prev, 0.0)
    stance = np.column_stack([net, neutral, max_hawk, max_dove, net_change, np.abs(net_change), novelty * np.abs(net), novelty * net_change])
    surface = np.column_stack([np.log(meta.n_words), np.log(meta.n_sentences), novelty])
    dummies = np.stack([(meta.event_type == t).to_numpy(float) for t in TYPES], axis=1)

    frame = meta.merge(targets.drop(columns=["event_type", "split", "market_et"]), on="event_id", how="left")
    frame["abs30"] = np.log(np.abs(frame.ret30) + 0.5)
    keep = ~frame.event_id.isin(EXCLUDED).to_numpy()
    tr = (frame.split == "train").to_numpy() & keep
    va = (frame.split == "val").to_numpy()
    w, dates = frame.weight.to_numpy(), frame.date.to_numpy()
    print(f"train {tr.sum()}  val {va.sum()}  stance seeds averaged; surface+stance feature columns {surface.shape[1]}+{stance.shape[1]}")

    def blocks(name):
        if name == "type":
            return dummies
        if name == "surface":
            return np.hstack([dummies, surface])
        if name == "stance":
            return np.hstack([dummies, surface, stance])
        if name in ("frozen_emb", "tuned_emb"):
            emb = frozen if name == "frozen_emb" else tuned
            mean, comp = pca_fit(emb[tr], PCA_K)
            return np.hstack([dummies, surface, (emb - mean) @ comp])
        raise ValueError(name)

    rng = np.random.default_rng(0)
    results = {}
    for target in ("premium20", "premium30", "abs30"):
        y = frame[target].to_numpy()
        base_pred, base_alpha = fit_predict(blocks("type")[tr], y[tr], w[tr], dates[tr], blocks("type")[va])
        base_err = (y[va] - base_pred) ** 2
        ref = np.average((y[va] - np.average(y[tr], weights=w[tr])) ** 2, weights=w[va])
        res = {"type_only": {"mse": float(np.average(base_err, weights=w[va])), "r2_vs_train_mean": float(1 - np.average(base_err, weights=w[va]) / ref),
                             "alpha": base_alpha}}
        for name in ("surface", "stance", "frozen_emb", "tuned_emb"):
            x = blocks(name)
            pred, alpha = fit_predict(x[tr], y[tr], w[tr], dates[tr], x[va])
            err = (y[va] - pred) ** 2
            gain = (base_err - err)[:, None]
            ci = bootstrap_gain(gain, dates[va], w[va], BOOTSTRAP)
            res[name] = {"mse": float(np.average(err, weights=w[va])), "r2_vs_train_mean": float(1 - np.average(err, weights=w[va]) / ref), "alpha": alpha,
                         "mse_gain_vs_type": float(np.average(gain[:, 0], weights=w[va])), "interval_10d": ci["10"][0], "interval_5d": ci["5"][0]}
        # shuffled-stance control: permute stance features within event type among train rows
        x_full = blocks("stance")
        gains = []
        idx_tr = np.flatnonzero(tr)
        for _ in range(args.shuffles):
            x_s = x_full.copy()
            perm = idx_tr.copy()
            for t in TYPES:
                members = idx_tr[(meta.event_type.to_numpy()[idx_tr] == t)]
                perm[np.isin(idx_tr, members)] = rng.permutation(members)
            x_s[idx_tr, dummies.shape[1] + surface.shape[1]:] = x_full[perm, dummies.shape[1] + surface.shape[1]:]
            pred, _ = fit_predict(x_s[tr], y[tr], w[tr], dates[tr], x_s[va])
            gains.append(float(np.average(base_err - (y[va] - pred) ** 2, weights=w[va])))
        res["stance_shuffled_train"] = {"mse_gain_vs_type_mean": float(np.mean(gains)), "mse_gain_vs_type_p05_p95": [float(np.percentile(gains, 5)), float(np.percentile(gains, 95))]}
        results[target] = res
        print(f"\n== {target}   (val MSE of type-only {res['type_only']['mse']:.4f}, R2 vs train mean {res['type_only']['r2_vs_train_mean']:+.3f})")
        for k, v in res.items():
            if k == "type_only":
                continue
            if "mse_gain_vs_type" in v:
                print(f"  {k:12s} gain {v['mse_gain_vs_type']:+.4f}  10d {np.round(v['interval_10d'], 4)}  R2 {v['r2_vs_train_mean']:+.3f}  alpha {v['alpha']}")
            else:
                print(f"  {k:22s} mean gain {v['mse_gain_vs_type_mean']:+.4f}  5-95% {np.round(v['mse_gain_vs_type_p05_p95'], 4)}")

    (out / "metrics.json").write_text(json.dumps({"rows": {"train": int(tr.sum()), "val": int(va.sum())}, "results": results, "pca_k": PCA_K,
                                                  "alphas": ALPHAS, "test_rows_read": 0}, indent=2) + "\n")


if __name__ == "__main__":
    main()
