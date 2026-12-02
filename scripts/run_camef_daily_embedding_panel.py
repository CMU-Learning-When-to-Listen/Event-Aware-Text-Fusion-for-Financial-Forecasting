#!/usr/bin/env python3
"""Daily news-embedding panel for yields and VIX with event-category baseline, deviation novelty and stress gating (CAMEF).

Motivation (literature read December 2, see results/camef-daily-embedding-panel-v1/summary.md): published text gains in finance come
from (a) many documents per day, (b) event-category and identity information that a no-text baseline can also use,
(c) text that is a *deviation* from recent coverage rather than a level, (d) state-dependent effects (FOMC semantic
novelty followed by stress dynamics only in high-stress states; Yang, Xing, Zhang), (e) multi-target pooling. Our earlier
event-level tests had none of (b)-(e) in the design. This script builds the session-panel form.

Cohort `CAMEF-C1DS-NEXTRV-v1`: train events up to 2017-10-04, validation events 2017-10-11 to 2021-01-05, chronological;
test events never opened; no price after the last validation date is used. Sessions: dates with FRED DGS2, DGS10 and
VIXCLS. An event dated d is assigned to the last session on or before d.

Targets (forward from the session close, h sessions): change in the 2-year yield (bp), 10-year yield (bp), 2s10s slope (bp)
and log VIX; standardised by their training standard deviation. Horizons h = 1 and h = 5.
Base      ridge on lagged 1-day and 5-day mean changes of the four series, log VIX / 2-year / slope levels, day-of-week,
          log(1 + count) of events per event category on the day (calendar and category information that does not use text)
          and the 5-session total. Fitted on train only.
Text arms predict the *baseline residual* (the text branch cannot explain what numbers explain):
  level     ridge on PCA-16 of the session's mean RoBERTa-large event-summary embedding (frozen), PCA fitted on train event-days
  dev       same, on the session's mean embedding minus the mean over events of the previous 22 sessions (novelty)
  pls       PLS (K by CV) on PCA-64 of the level embedding, all four standardised residual targets jointly
  gate_dev  ridge on [dev, dev x highstress] with highstress = VIX above the train 67th percentile
  gate_lvl  same on level
Pre-specified primary tests (Bonferroni 2, intervals reported at 97.5%):
  P1  `pls` at h = 1, mean over the four targets of the standardised squared-error gain over base
  P2  `gate_dev` at h = 5 for log VIX
Everything else is an ablation. Ridge penalty / PLS K by 5-fold contiguous-block CV on train with an h-session purge.
Validation scored once. Interval: 10-block bootstrap resampling contiguous blocks of max(20, 2h) sessions. Control: the
training text rows are circularly shifted by a random offset of at least 60 sessions (100 draws, hyper-parameters fixed at
the real CV choice) and scored on the real validation text. A claim needs the interval above zero AND the real gain above
the control's 95th percentile.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA

ROOT = Path("/Users/a971071/Desktop/project")
TRAIN_END = pd.Timestamp("2017-10-04")
VAL_END = pd.Timestamp("2021-01-05")
SERIES = ("y2", "y10", "slope", "lvix")
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def load_fred(name):
    d = pd.read_csv(ROOT / "fred" / f"{name}.csv")
    d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"])
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.set_index("date")["v"]


def build_sessions():
    f = pd.concat({"y2": load_fred("DGS2"), "y10": load_fred("DGS10"), "vix": load_fred("VIXCLS")}, axis=1).dropna()
    f = f[(f.index >= "2008-01-01") & (f.index <= VAL_END)]
    lv = pd.DataFrame({"y2": f.y2 * 100, "y10": f.y10 * 100}, index=f.index)
    lv["slope"] = lv.y10 - lv.y2
    lv["lvix"] = np.log(f.vix)
    return lv


def ridge_fit(x, y, alpha):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    pen = alpha * np.eye(z.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(z.T @ z + pen, z.T @ y)
    return lambda xn: np.column_stack([np.ones(len(xn)), (xn - mean) / scale]) @ beta


def folds(n, h, k=5):
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        lo, hi = edges[i], edges[i + 1]
        tr = np.r_[0 : max(0, lo - h), min(n, hi + h) : n].astype(int)
        yield tr, np.arange(lo, hi)


def cv_choice(fit_fn, grid, x, y, h):
    best, best_loss = grid[0], np.inf
    for g in grid:
        loss = 0.0
        for tr, te in folds(len(x), h):
            loss += ((fit_fn(x[tr], y[tr], g)(x[te]) - y[te]) ** 2).sum()
        if loss < best_loss:
            best, best_loss = g, loss
    return best


def pls_fit(x, y, k):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    m = PLSRegression(n_components=int(k), scale=False).fit((x - mean) / scale, y)
    return lambda xn: m.predict((xn - mean) / scale).reshape(len(xn), -1)


def block_ci(gain, block, reps=2000, seed=0, level=0.95):
    n = len(gain)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = gain[idx.reshape(reps, -1)[:, :n]].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "11785-GS-Fuse-person2/results/camef-daily-embedding-panel-v1"))
    ap.add_argument("--emb", default="roberta")
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lv = build_sessions()
    dates = lv.index
    n = len(dates)
    ev = pd.read_csv(ROOT / "camef_nextrv/targets.csv", parse_dates=["date"])[["event_id", "date", "event_type", "split"]]
    z = np.load(ROOT / "camef_nextrv/embeddings.npz", allow_pickle=True)
    emb = pd.DataFrame(z[args.emb].astype(np.float32), index=z["event_id"])
    ev = ev[ev.event_id.isin(emb.index)].copy()
    pos = np.searchsorted(dates.values, ev.date.values, side="right") - 1
    ev = ev[pos >= 0].copy()
    ev["s"] = pos[pos >= 0]
    X_ev = emb.loc[ev.event_id].values
    train_ev = (ev.date <= TRAIN_END).values

    # event counts per category
    types = sorted(ev.event_type.unique())
    cnt = np.zeros((n, len(types)))
    for j, t in enumerate(types):
        np.add.at(cnt[:, j], ev.s.values[ev.event_type.values == t], 1)
    day_n = cnt.sum(1)
    tot5 = pd.Series(day_n).rolling(5, min_periods=1).sum().values

    # daily mean embedding (zero where no events; rows with events flagged)
    d_emb = np.zeros((n, X_ev.shape[1]), dtype=np.float32)
    np.add.at(d_emb, ev.s.values, X_ev)
    has = day_n > 0
    d_emb[has] /= day_n[has, None]
    # train PCA on train event-days
    train_days = np.where(has & (dates <= TRAIN_END))[0]
    mu = d_emb[train_days].mean(0)
    pca = PCA(n_components=64, random_state=0).fit(d_emb[train_days] - mu)
    P = np.zeros((n, 64), dtype=np.float32)
    P[has] = pca.transform(d_emb[has] - mu)
    # deviation: day embedding minus the mean over events of the previous 22 sessions
    csum = np.cumsum(np.vstack([np.zeros((1, d_emb.shape[1])), d_emb * day_n[:, None]]), 0)
    ccnt = np.concatenate([[0], np.cumsum(day_n)])
    dev = np.zeros((n, 64), dtype=np.float32)
    for i in range(n):
        lo = max(0, i - 22)
        c = ccnt[i] - ccnt[lo]
        if has[i] and c > 0:
            prev = (csum[i] - csum[lo]) / c
            dev[i] = pca.transform((d_emb[i] - prev + mu)[None] - mu)[0]

    # targets and baseline features
    L = lv[list(SERIES)].values
    d1 = np.vstack([np.zeros((1, 4)), np.diff(L, axis=0)])
    d5m = pd.DataFrame(d1).rolling(5, min_periods=1).mean().values
    dow = np.eye(5)[dates.dayofweek.values][:, :4]
    base_x = np.column_stack([d1, d5m, L[:, 3], L[:, 0], L[:, 2], dow, np.log1p(cnt), np.log1p(tot5)])
    highstress_thr = np.quantile(np.exp(L[dates <= TRAIN_END, 3]), 0.67)
    hs = (np.exp(L[:, 3]) > highstress_thr).astype(float)[:, None]

    results = {"config": {"emb": args.emb, "n_sessions": n, "n_events": int(len(ev)), "highstress_vix": float(highstress_thr),
                          "test_rows_read": 0}}
    last_val = n - 1
    train_last = int(np.where(dates <= TRAIN_END)[0].max())
    rng = np.random.default_rng(7)
    for h in args.horizons:
        # h = 0 is the same-session (explanatory) control: target = change from the previous close to this close, text of
        # the same session, baseline lags shifted by one session. It is NOT a forecast.
        Yfull = np.full((n, 4), np.nan)
        if h == 0:
            Yfull[1:] = L[1:] - L[:-1]
            end = np.arange(n)
            bx = base_x.copy()
            bx[1:, :11] = base_x[:-1, :11]
            bx[0, :11] = 0.0
        else:
            Yfull[: n - h] = L[h:] - L[: n - h]
            end = np.arange(n) + h
            bx = base_x
        valid = ~np.isnan(Yfull[:, 0])
        ids = np.arange(n)
        tr = ids[valid & (end <= train_last)]
        va = ids[valid & (ids > train_last) & (end <= last_val)]
        sd = Yfull[tr].std(0)
        Ytr, Yva = Yfull[tr] / sd, Yfull[va] / sd
        hp = max(h, 1)
        h_save, h = h, hp  # purge length for CV / block size below
        # base
        bfit = []
        for k in range(4):
            a = cv_choice(ridge_fit, ALPHAS, bx[tr], Ytr[:, k], h)
            bfit.append(ridge_fit(bx[tr], Ytr[:, k], a))
        btr = np.column_stack([f(bx[tr]) for f in bfit])
        bva = np.column_stack([f(bx[va]) for f in bfit])
        Rtr = Ytr - btr
        e_base = (Yva - bva) ** 2  # (n_val, 4)
        res_h = {"n_train": int(len(tr)), "n_val": int(len(va)), "base_mse_std": e_base.mean(0).tolist()}

        def arm(name, feat_fn, kind, targets):
            """feat_fn(idx_array)->features; fit text on baseline residual for the given target columns."""
            Ftr, Fva = feat_fn(tr), feat_fn(va)
            cols = list(targets)
            if kind == "ridge":
                al = [cv_choice(ridge_fit, ALPHAS, Ftr, Rtr[:, c], h) for c in cols]
                pva = np.column_stack([ridge_fit(Ftr, Rtr[:, c], a)(Fva) for c, a in zip(cols, al)])
                hyper = al
            else:
                k = cv_choice(pls_fit, (1, 2, 3, 4), Ftr, Rtr[:, cols], h)
                pva = pls_fit(Ftr, Rtr[:, cols], k)(Fva).reshape(len(va), len(cols))
                hyper = int(k)
            e_arm = (Yva[:, cols] - bva[:, cols] - pva) ** 2
            diff = (e_base[:, cols] - e_arm).mean(1)  # per-session mean standardised gain over targets
            gain = float(diff.mean())
            rel = float(diff.mean() / e_base[:, cols].mean())
            blk = max(20, 2 * h)
            lo, hi = block_ci(diff, blk)
            lo975, hi975 = block_ci(diff, blk, level=0.975)
            # control: shift training text rows
            cg = []
            for _ in range(args.draws):
                off = int(rng.integers(60, len(tr) - 60))
                Fs = np.roll(Ftr, off, axis=0)
                if kind == "ridge":
                    pv = np.column_stack([ridge_fit(Fs, Rtr[:, c], a)(Fva) for c, a in zip(cols, hyper)])
                else:
                    pv = pls_fit(Fs, Rtr[:, cols], hyper)(Fva).reshape(len(va), len(cols))
                e_c = (Yva[:, cols] - bva[:, cols] - pv) ** 2
                cg.append(float((e_base[:, cols] - e_c).mean()))
            return {"gain_std_mse": gain, "gain_rel": rel, "ci95": [lo, hi], "ci975": [lo975, hi975], "hyper": hyper,
                    "control_mean": float(np.mean(cg)), "control_p95": float(np.quantile(cg, 0.95)),
                    "targets": [SERIES[c] for c in cols]}

        lvl = lambda ix: P[ix, :16]
        dv = lambda ix: dev[ix, :16]
        glvl = lambda ix: np.column_stack([P[ix, :16], P[ix, :16] * hs[ix]])
        gdev = lambda ix: np.column_stack([dev[ix, :16], dev[ix, :16] * hs[ix]])
        full = lambda ix: P[ix, :64]
        arms = {}
        all_t = [0, 1, 2, 3]
        arms["pls"] = arm("pls", full, "pls", all_t)
        for nm, fn in (("level", lvl), ("dev", dv), ("gate_lvl", glvl), ("gate_dev", gdev)):
            arms[nm] = arm(nm, fn, "ridge", all_t)
            for c in all_t:
                arms[f"{nm}:{SERIES[c]}"] = arm(nm, fn, "ridge", [c])
        res_h["arms"] = arms
        h = h_save
        results[f"h{h}"] = res_h
        print(f"h={h}", {k: round(v["gain_rel"] * 100, 2) for k, v in arms.items() if ":" not in k}, flush=True)
    if "h1" in results and "h5" in results:
        results["primary"] = {
            "P1_pls_h1": results["h1"]["arms"]["pls"],
            "P2_gate_dev_h5_lvix": results["h5"]["arms"]["gate_dev:lvix"],
        }
    (out / f"metrics_{args.emb}{args.tag}.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results.get("primary", {}), indent=1))


if __name__ == "__main__":
    main()
