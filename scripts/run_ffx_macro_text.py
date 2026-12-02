#!/usr/bin/env python3
"""Does the text of the official release add to the numerical surprise? M3 (text) vs M2 (surprise), no labels in the text.

Builds on `run_ffx_macro_surprise.py` (same calendar, panel, targets, ridge/CV/bootstrap helpers; read its docstring).
Text: original BLS release text (Employment Situation, CPI, PPI; `fetch_bls_release_text.py`) -> frozen encoder
embeddings (`embed_release_text.py`). Per series (empsit, cpi, ppi): PCA(4) fitted on training-period releases of that
series plus the novelty of the release (1 - cosine to the previous release of the same series), centred and scaled with
training statistics; zero on days without that release. Scope: only the 3 BLS families have official text here
(retail sales is Census, ISM is private, claims/GDP/PCE not fetched), and the surprises of every type stay in M2.
Models (ridge, purged contiguous 5-fold CV on train):
  M2  M1 + standardised surprises (clipped at +-5 training SD; the 2020 claims surprises are hundreds of SD)
  M3  M2 + text block
Pre-specified primary: M3 vs M2 on the 2-year yield change, scored on days with at least one of the three releases;
the 95% 10-release-day block-bootstrap interval of the MSE gain must be above zero and the gain must exceed the 95th
percentile of the control (text rows permuted among training days of the same series, 100 draws). Other targets
(5-year yield, S&P 500 return, volatility surprise) and all-days scoring are secondary.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ffx_macro_surprise as base  # noqa: E402
from build_camef_daily_vol_targets import daily_rv  # noqa: E402

SERIES = {"empsit": ("nfp", "unemp", "ahe"), "cpi": ("cpi", "core_cpi"), "ppi": ("ppi", "core_ppi"),
          "gdp_adv": ("gdp_adv",), "pce": ("core_pce",), "claims": ("claims",)}  # BLS, BEA, DOL official text
K = 4


def panel(args):
    cal = base.load_calendar(args.calendar)
    rv = daily_rv(args.prices)
    rv = rv.loc[rv.index <= base.VAL_END]
    sessions = rv.index
    pos = sessions.searchsorted(cal.date.to_numpy(), side="left")
    cal = cal[pos < len(sessions)].copy()
    cal["session"] = sessions[pos[pos < len(sessions)]]
    sd = cal[cal.session <= base.TRAIN_END].groupby("type").surprise_raw.std()
    cal["z"] = (cal.surprise_raw / cal.type.map(sd)).clip(-5, 5)
    types = list(base.TYPES)
    day = cal.pivot_table(index="session", columns="type", values="z", aggfunc="sum").reindex(columns=types).fillna(0.0)
    present = cal.assign(one=1.0).pivot_table(index="session", columns="type", values="one", aggfunc="max").reindex(columns=types).fillna(0.0)
    present = present.reindex(day.index)
    lr = np.log(rv.rv.replace(0, np.nan))
    har = pd.DataFrame({"y0": lr, "c1": lr.shift(1), "c5": np.log(rv.rv.rolling(5).mean()).shift(1),
                        "c22": np.log(rv.rv.rolling(22).mean()).shift(1)}).dropna()
    fit = har[har.index <= base.TRAIN_END]
    xh = np.column_stack([np.ones(len(fit)), fit[["c1", "c5", "c22"]].to_numpy()])
    beta = np.linalg.lstsq(xh, fit.y0.to_numpy(), rcond=None)[0]
    vol = har.y0 - np.column_stack([np.ones(len(har)), har[["c1", "c5", "c22"]].to_numpy()]) @ beta
    targets = {"spx_ret": 10_000 * np.log(rv.close).diff(), "vol_surprise": vol}
    for s in ("DGS2", "DGS5"):
        f = pd.read_csv(Path(args.fred_dir) / f"{s}.csv", na_values=".")
        f.columns = ["date", "v"]
        f["date"] = pd.to_datetime(f.date)
        f = f[f.date <= base.VAL_END].dropna().set_index("date").v
        targets[f"d{s.lower()}"] = 100 * f.diff()
    return day, present, targets, sessions, types


def text_blocks(args, day, sessions, names):
    z = np.load(Path(args.embeddings))
    emb, series, date = z[args.encoder], z["series"], pd.to_datetime(z["date"])
    blocks, has = {}, {}
    for s in names:
        idx = np.flatnonzero(series == s)
        idx = idx[np.argsort(date[idx])]
        e = emb[idx]
        e_unit = e / np.linalg.norm(e, axis=1, keepdims=True)
        nov = np.r_[np.nan, 1 - (e_unit[1:] * e_unit[:-1]).sum(1)]
        pos = sessions.searchsorted(date[idx].to_numpy(), side="left")
        ok = pos < len(sessions)
        sess = sessions[pos[ok]]
        e, nov = e[ok], nov[ok]
        train = sess <= base.TRAIN_END
        mu = e[train].mean(0)
        _, _, vt = np.linalg.svd(e[train] - mu, full_matrices=False)
        scores = (e - mu) @ vt[:K].T
        nov = np.where(np.isnan(nov), np.nanmean(nov[train]), nov)
        f = np.column_stack([scores, nov])
        f = (f - f[train].mean(0)) / (f[train].std(0) + 1e-8)
        frame = pd.DataFrame(f, index=sess).groupby(level=0).mean().reindex(day.index)
        has[s] = frame.notna().all(axis=1).to_numpy()
        blocks[s] = frame.fillna(0.0).to_numpy()
    return blocks, has


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calendar", required=True)
    p.add_argument("--prices", required=True)
    p.add_argument("--fred-dir", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--encoder", default="roberta", choices=("roberta", "finbert"))
    p.add_argument("--series", default="empsit,cpi,ppi", help="text families to include (embeddings must contain them)")
    p.add_argument("--train-end", default="2015-12-31")
    p.add_argument("--val-end", default="2019-12-31")
    p.add_argument("--score-start", default="1900-01-01")
    p.add_argument("--shuffles", type=int, default=100)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    base.TRAIN_END, base.VAL_END = pd.Timestamp(args.train_end), pd.Timestamp(args.val_end)

    day, present, targets, sessions, types = panel(args)
    names = args.series.split(",")
    blocks, has = text_blocks(args, day, sessions, names)
    text = np.hstack([blocks[s] for s in names])
    has_any = np.any([has[s] for s in names], axis=0)
    out = {"series": names, "encoder": args.encoder, "train_end": args.train_end, "val_end": args.val_end, "score_start": args.score_start,
           "days_with_text": int(has_any.sum()), "targets": {}}
    rng = np.random.default_rng(11)
    for name, series in targets.items():
        d = pd.DataFrame({"y": series, "lag": series.shift(1)}).reindex(day.index)
        ok = d.notna().all(axis=1).to_numpy()
        days_ = day.index[ok]
        y = d.y.to_numpy()[ok]
        x0 = np.zeros((ok.sum(), 0)) if name == "vol_surprise" else d[["lag"]].to_numpy()[ok]
        x1 = np.column_stack([x0, present.to_numpy()[ok]])
        zs = day.to_numpy()[ok]
        x2 = np.column_stack([x1, np.abs(zs) if name == "vol_surprise" else zs])
        t_all = text[ok]
        x3 = np.column_stack([x2, t_all])
        has_ok = has_any[ok]
        tr = np.flatnonzero(days_ <= base.TRAIN_END)
        va = np.flatnonzero((days_ > base.TRAIN_END) & (days_ >= pd.Timestamp(args.score_start)))
        a2, a3 = base.cv_alpha(x2[tr], y[tr]), base.cv_alpha(x3[tr], y[tr])
        e2 = (y[va] - base.ridge(x2[tr], y[tr], a2)(x2[va])) ** 2
        e3 = (y[va] - base.ridge(x3[tr], y[tr], a3)(x3[va])) ** 2
        entry = {"train_days": len(tr), "val_days": len(va), "val_days_with_text": int(has_ok[va].sum()), "alpha": {"M2": a2, "M3": a3}}
        for scope, m in (("text_days", has_ok[va]), ("all_days", np.ones(len(va), bool))):
            g = (e2 - e3)[m]
            ci = base.block_ci(g)
            entry[scope] = {"n": int(m.sum()), "mse_M2": float(e2[m].mean()), "mse_M3": float(e3[m].mean()), "gain": float(g.mean()),
                            "share": float(g.mean() / e2[m].mean()), "ci95": ci[:2], "ci_bonferroni": ci[2:]}
        ctrl = []
        for _ in range(args.shuffles):
            tp = t_all.copy()
            for s_i, s in enumerate(names):
                cols = slice(s_i * (K + 1), (s_i + 1) * (K + 1))
                rows = tr[has[s][ok][tr]]
                tp[rows, cols] = t_all[rng.permutation(rows)][:, cols]
            xp = np.column_stack([x2, tp])
            ep = (y[va] - base.ridge(xp[tr], y[tr], a3)(xp[va])) ** 2
            ctrl.append(float((e2 - ep)[has_ok[va]].mean()))
        entry["text_days"]["control_mean"], entry["text_days"]["control_p95"] = float(np.mean(ctrl)), float(np.percentile(ctrl, 95))
        out["targets"][name] = entry
        c = entry["text_days"]
        print(f"{name:13s} train {len(tr)} val {len(va)} (text days {c['n']})  MSE M2 {c['mse_M2']:.3f} M3 {c['mse_M3']:.3f} | gain {c['gain']:+.3f} "
              f"({100 * c['share']:+.1f}%) 95% [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] Bonf [{c['ci_bonferroni'][0]:+.3f},{c['ci_bonferroni'][1]:+.3f}] "
              f"control mean {c['control_mean']:+.3f} p95 {c['control_p95']:+.3f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
