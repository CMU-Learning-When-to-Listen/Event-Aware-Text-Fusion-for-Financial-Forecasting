#!/usr/bin/env python3
"""Evaluate the masked-text confirmation runs (rules: docs/experiments/DIRECTION_FT_CONFIRM_PREREG.md).

Arms: mreal (masked, real pairing, hold-out early stopping), mshuf (masked, pairing broken, scored at step 978), ushuf (unmasked,
pairing broken, step 978), plus the first study's unmasked real runs (roberta_real, early stopped) for reference.
Gains are the same as in eval_direction_ft.py (standardised squared-error reduction against the baseline, 10-block bootstrap).
Primary: P3 = mreal h = 0 aggregate, P4 = mreal h = 1 aggregate, whole window, 97.5% intervals, real minus mshuf (step 978).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_direction_ft import ROOT, diffs, session_g, summarize  # noqa: E402


def load(files, key, ev_index, n_ev):
    preds = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        if key not in z.files:
            continue
        p = np.zeros((n_ev, 32), np.float32)
        p[[ev_index[e] for e in z["val_event_id"]]] = z[key]
        preds.append(p)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "camef_nextrv/ft_confirm_runs"))
    ap.add_argument("--first", default=str(ROOT / "camef_nextrv/ft_runs"))
    ap.add_argument("--targets", default=str(ROOT / "camef_nextrv/direction_ft_targets.npz"))
    ap.add_argument("--out", default=str(ROOT / "11785-GS-Fuse-person2/results/camef-direction-ft-confirm-v1/metrics.json"))
    args = ap.parse_args()
    T = np.load(args.targets, allow_pickle=True)
    Y, B, vav, dates = T["Y"], T["B"], T["vav"], T["dates"]
    eid, esess, etrain = T["event_id"], T["event_session"], T["event_train"]
    ev_index = {e: i for i, e in enumerate(eid)}
    in_val = ~etrain
    n = len(dates)
    agg, ind = [0, 1, 2, 3], list(range(4, 16))
    runs, first = Path(args.runs), Path(args.first)
    arms = {
        "mreal_early": (sorted(runs.glob("mreal_s*.npz")), "val_pred"),
        "mreal_step978": (sorted(runs.glob("mreal_s*.npz")), "val_step978"),
        "mreal_last": (sorted(runs.glob("mreal_s*.npz")), "val_final"),
        "mshuf_step978": (sorted(runs.glob("mshuf_s*.npz")), "val_step978"),
        "mshuf_step815": (sorted(runs.glob("mshuf_s*.npz")), "val_step815"),
        "mshuf_last": (sorted(runs.glob("mshuf_s*.npz")), "val_final"),
        "mshuf_early": (sorted(runs.glob("mshuf_s*.npz")), "val_pred"),
        "ushuf_step978": (sorted(runs.glob("ushuf_s*.npz")), "val_step978"),
        "ushuf_last": (sorted(runs.glob("ushuf_s*.npz")), "val_final"),
        "ureal_first_study": (sorted(first.glob("roberta_real_s*.npz")), "val_pred"),
    }
    series, ens, res = {}, {}, {}
    for name, (files, key) in arms.items():
        preds = load(files, key, ev_index, len(eid))
        if not preds:
            continue
        g = session_g(np.mean(preds, 0), esess, n, in_val)
        ens[name] = g
        r = {"n_seeds": len(preds)}
        for hi, hn in ((0, "h0"), (1, "h1")):
            for grp, cols in (("agg", agg), ("ind", ind)):
                rows, d, e0, _ = diffs(Y, B, vav, g, hi, cols)
                series[(name, hn, grp)] = (rows, d)
                r[f"{hn}_{grp}"] = {"ci975": summarize(rows, dates, d, e0, 0.975)}
                sg = [float(diffs(Y, B, vav, session_g(p, esess, n, in_val), hi, cols)[1].mean()) for p in preds]
                r[f"{hn}_{grp}"]["per_seed_gain"] = sg
        res[name] = r
    comps = {}
    for a, b in (("mreal_early", "mshuf_step978"), ("mreal_step978", "mshuf_step978"), ("mreal_last", "mshuf_last"),
                 ("ureal_first_study", "ushuf_step978"), ("mreal_early", "ushuf_step978")):
        if a in ens and b in ens:
            c = {}
            for hn in ("h0", "h1"):
                for grp in ("agg", "ind"):
                    rows, da = series[(a, hn, grp)]
                    _, db = series[(b, hn, grp)]
                    c[f"{hn}_{grp}"] = summarize(rows, dates, da - db, np.ones(len(rows)), 0.975)
            comps[f"{a} minus {b}"] = c
    res["comparisons"] = comps
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        if name == "comparisons":
            continue
        print(f"{name} seeds={r['n_seeds']}")
        for k in ("h0_agg", "h0_ind", "h1_agg", "h1_ind"):
            print("  ", k, {w: f"{v['gain_rel']*100:+.2f}% [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]" for w, v in r[k]["ci975"].items()})
    for name, c in comps.items():
        print(name)
        for k, v in c.items():
            print("  ", k, {w: f"{x['gain']:+.4f} [{x['ci'][0]:+.4f},{x['ci'][1]:+.4f}]" for w, x in v.items()})


if __name__ == "__main__":
    main()
