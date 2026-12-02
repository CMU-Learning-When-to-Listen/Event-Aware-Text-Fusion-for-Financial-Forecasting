#!/usr/bin/env python3
"""Evaluate the end-to-end direction fine-tuning runs (rules in docs/experiments/DIRECTION_FT_PREREG.md).

For each backbone and arm (real, shuf) the available seeds are averaged into an ensemble g(event); events are averaged within
their session (0 if none); forecast = baseline B + g. Gain = mean over the targets of the group (aggregate: 2-year yield, 10-year
yield, log VIX, market; industry: 12 relative returns) of the standardised squared-error reduction against B, per validation
session; interval = 10-block bootstrap (blocks of 20 sessions). Windows: all (2017-10 to 2021-01), A (to 2019-12-31),
B (2020-01-01 on). Primary quantities: P1 (RoBERTa) and P2 (Qwen), h = 0 aggregate, whole window, 97.5% intervals, plus real
minus shuf (paired by session) and the window-B point estimate. Everything else descriptive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_camef_daily_embedding_panel import block_ci  # noqa: E402

ROOT = Path("/Users/a971071/Desktop/project")


def load_arm(d, bb, arm, ev_index, n_ev):
    files = sorted(d.glob(f"{bb}_{arm}_s*.npz"))
    preds = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        p = np.zeros((n_ev, 32), np.float32)
        p[[ev_index[e] for e in z["val_event_id"]]] = z["val_pred"]
        preds.append(p)
    return files, preds


def session_g(pred_event, esess, n_sess, in_val):
    g = np.zeros((n_sess, 32))
    c = np.zeros(n_sess)
    np.add.at(g, esess[in_val], pred_event[in_val])
    np.add.at(c, esess[in_val], 1)
    g[c > 0] /= c[c > 0, None]
    return g


def diffs(Y, B, vav, g, hi, cols):
    rows = np.where(vav[:, hi])[0]
    y, b = Y[rows, hi][:, cols], B[rows, hi][:, cols]
    gg = g[rows][:, [c + 16 * hi for c in cols]]
    e0, e1 = (y - b) ** 2, (y - b - gg) ** 2
    return rows, (e0 - e1).mean(1), e0.mean(1), (e0 - e1)


def summarize(rows, dates, d, e0, level):
    out = {}
    for w, m in (("all", np.ones(len(rows), bool)), ("A", dates[rows] <= "2019-12-31"), ("B", dates[rows] >= "2020-01-01")):
        if m.sum() < 30:
            continue
        lo, hi = block_ci(d[m], 20, level=level)
        out[w] = {"n": int(m.sum()), "gain": float(d[m].mean()), "gain_rel": float(d[m].mean() / e0[m].mean()), "ci": [lo, hi]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "camef_nextrv/ft_runs"))
    ap.add_argument("--targets", default=str(ROOT / "camef_nextrv/direction_ft_targets.npz"))
    ap.add_argument("--out", default=str(ROOT / "11785-GS-Fuse-person2/results/camef-direction-ft-v1/metrics.json"))
    args = ap.parse_args()
    T = np.load(args.targets, allow_pickle=True)
    Y, B, vav, dates = T["Y"], T["B"], T["vav"], T["dates"]
    eid, esess, etrain = T["event_id"], T["event_session"], T["event_train"]
    ev_index = {e: i for i, e in enumerate(eid)}
    in_val = ~etrain
    n = len(dates)
    names = list(T["names"])
    agg, ind = [0, 1, 2, 3], list(range(4, 16))
    res = {}
    for bb in ("roberta", "qwen"):
        files = {}
        ens = {}
        series = {}
        for arm in ("real", "shuf"):
            fl, preds = load_arm(Path(args.runs), bb, arm, ev_index, len(eid))
            files[arm] = [f.stem for f in fl]
            if not preds:
                continue
            g_ens = session_g(np.mean(preds, 0), esess, n, in_val)
            ens[arm] = g_ens
            r = {"n_seeds": len(preds)}
            for hi, hname in ((0, "h0"), (1, "h1")):
                for grp, cols in (("agg", agg), ("ind", ind)):
                    rows, d, e0, per = diffs(Y, B, vav, g_ens, hi, cols)
                    series[(arm, hname, grp)] = (rows, d)
                    r[f"{hname}_{grp}"] = {"ci95": summarize(rows, dates, d, e0, 0.95), "ci975": summarize(rows, dates, d, e0, 0.975)}
                    if grp == "agg":
                        r[f"{hname}_agg"]["per_target_all"] = {names[c]: float(per[:, k].mean() / e0.mean() * len(cols)) for k, c in enumerate(cols)}
                    # per-seed gains
                    sg = []
                    for p in preds:
                        gs = session_g(p, esess, n, in_val)
                        sg.append(float(diffs(Y, B, vav, gs, hi, cols)[1].mean()))
                    r[f"{hname}_{grp}"]["per_seed_gain"] = sg
            res[f"{bb}_{arm}"] = r
        if "real" in ens and "shuf" in ens:
            comp = {}
            for hname in ("h0", "h1"):
                for grp in ("agg", "ind"):
                    rows, dr = series[("real", hname, grp)]
                    _, ds = series[("shuf", hname, grp)]
                    e0 = np.ones(len(rows))
                    comp[f"{hname}_{grp}"] = {"real_minus_shuf": summarize(rows, dates, dr - ds, e0, 0.975)}
            res[f"{bb}_real_vs_shuf"] = comp
        res[f"{bb}_files"] = files
        chosen = Path(args.runs) / f"chosen_{bb}.json"
        if chosen.exists():
            res[f"{bb}_chosen"] = json.load(open(chosen))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    for bb in ("roberta", "qwen"):
        for arm in ("real", "shuf"):
            r = res.get(f"{bb}_{arm}")
            if not r:
                continue
            print(f"{bb} {arm} seeds={r['n_seeds']}")
            for k in ("h0_agg", "h0_ind", "h1_agg", "h1_ind"):
                s = r[k]["ci975"]
                print("  ", k, {w: f"{v['gain_rel']*100:+.2f}% [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]" for w, v in s.items()},
                      "per-seed", [round(x, 4) for x in r[k]["per_seed_gain"]][:6])
        c = res.get(f"{bb}_real_vs_shuf")
        if c:
            for k, v in c.items():
                print(f"   {bb} real-shuf {k}", {w: f"{x['gain']:+.4f} [{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}]" for w, x in v["real_minus_shuf"].items()})


if __name__ == "__main__":
    main()
