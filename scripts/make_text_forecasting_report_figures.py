#!/usr/bin/env python3
"""Figures for results/text-forecasting-report-v1/report.md (all numbers read from committed metrics or local run files).

Inputs: results/*/metrics*.json (committed) and, for the fine-tuning traces and the per-year / per-target decomposition,
the local run files (not in git) under camef_nextrv/ft_runs and camef_nextrv/ft_confirm_runs plus direction_ft_targets.npz.
The extractor F1 values are copied from results/text-signal-synthesis-v1/summary.md (section 1).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_direction_ft import diffs, session_g  # noqa: E402
from eval_direction_ft_confirm import load  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
DATA = Path("/Users/a971071/Desktop/project/camef_nextrv")
OUT = RES / "text-forecasting-report-v1" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"daily": "#7f7f7f", "zs": "#1f77b4", "ft": "#d62728", "mft": "#ff7f0e", "ctrl": "#9ecae1"}


def rel_ci(entry, key):
    """Relative (percent of baseline MSE) point and interval from an entry with absolute gain and interval."""
    g_abs = entry.get("gain_std_mse", entry.get("gain"))
    scale = entry["gain_rel"] / g_abs if g_abs else 0.0
    lo, hi = entry[key]
    return 100 * entry["gain_rel"], 100 * lo * scale, 100 * hi * scale


def fig_extractor():
    arms = ["Llama-1B\nfrozen probe", "Llama-1B\nQ-Former", "Llama-1B\nLoRA", "Qwen-7B\nfrozen probe", "Qwen-7B\nLoRA", "FinBERT\nfull FT",
            "RoBERTa-L\nfull FT", "Llama-1B LoRA\nshuffled labels"]
    off = [0.575, 0.575, 0.635, 0.600, 0.652, 0.622, 0.697, 0.331]
    tmp = [0.547, 0.544, 0.627, 0.578, 0.639, 0.573, 0.677, 0.322]
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.bar(x - 0.2, off, 0.4, label="official split", color="#1f77b4")
    ax.bar(x + 0.2, tmp, 0.4, label="temporal split (test >= 2016)", color="#aec7e8")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=7)
    ax.set_ylabel("test macro-F1")
    ax.axhline(1 / 3, color="k", lw=0.6, ls=":")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("Reading works: FOMC hawkish/dovish/neutral sentence classification")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_extractor_f1.png")
    plt.close(fig)


def forest_rows():
    rows = []
    for emb in ("roberta", "qwen"):
        d = json.load(open(RES / f"camef-daily-embedding-panel-v1/metrics_{emb}.json"))["primary"]
        for k, lab in (("P1_pls_h1", "pooled PLS, h=1"), ("P2_gate_dev_h5_lvix", "stress-gated novelty, log VIX h=5")):
            r = rel_ci(d[k], "ci975")
            rows.append((f"Daily panel, frozen {emb}: {lab}", *r, "daily"))
    zs = json.load(open(RES / "camef-direction-crosssection-v1/metrics_profile_base_masked.json"))["primary"]
    z20 = json.load(open(RES / "camef-direction-crosssection-v1/metrics_qwen7b_base_2020only.json"))["primary"]
    for k, lab in (("PC", "same session, aggregate"), ("F1", "next session, aggregate"), ("CS1", "next session, industries")):
        rows.append((f"Zero-shot labels 2017-19: {lab}", *rel_ci(zs[k], "ci9875"), "zs"))
    for k, lab in (("PC", "same session, aggregate"), ("F1", "next session, aggregate")):
        rows.append((f"Zero-shot labels 2020 only: {lab}", *rel_ci(z20[k], "ci9875"), "zs"))
    ft = json.load(open(RES / "camef-direction-ft-v1/metrics.json"))["roberta_real"]
    cf = json.load(open(RES / "camef-direction-ft-confirm-v1/metrics.json"))["mreal_early"]
    for src, tag, col in ((ft, "Fine-tuned RoBERTa", "ft"), (cf, "Fine-tuned RoBERTa, masked", "mft")):
        for h, hl in (("h0_agg", "same session"), ("h1_agg", "next session")):
            for w, wl in (("all", "2017-20"), ("B", "2020 only")):
                rows.append((f"{tag} {wl}: {hl}", *rel_ci(src[h]["ci975"][w], "ci"), col))
    return rows


def fig_forest():
    rows = forest_rows()
    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    for i, (lab, g, lo, hi, col) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=C[col], lw=2)
        ax.plot([g], [i], "o", color=C[col], ms=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("gain over the no-text baseline (% of standardised MSE)\nbars: block-bootstrap intervals (97.5% or 98.75%)", fontsize=8)
    ax.set_title("CAMEF text studies, validation 2017-10 to 2021-01", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_forest.png")
    plt.close(fig)
    return rows


def fig_profile():
    d = json.load(open(RES / "camef-direction-crosssection-v1/metrics_profile_base_masked.json"))
    hs = ["h-2", "h-1", "h0", "h1", "h2", "h3", "h5"]
    g, lo, hi = [], [], []
    for h in hs:
        r = rel_ci(d[h]["aggregate"], "ci95")
        g.append(r[0]), lo.append(r[1]), hi.append(r[2])
    x = np.arange(len(hs))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(x, g, color=["#bbb", "#bbb", C["zs"], C["zs"], "#bbb", "#bbb", "#bbb"])
    ax.errorbar(x, g, yerr=[np.array(g) - np.array(lo), np.array(hi) - np.array(g)], fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels([h.replace("h", "") for h in hs])
    ax.set_xlabel("target session relative to the event session")
    ax.set_ylabel("gain (% of MSE)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Zero-shot direction labels: horizon profile (aggregate)")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_horizon_profile.png")
    plt.close(fig)


def fig_traces():
    def mean_trace(files):
        tr = [np.load(f, allow_pickle=True)["trace"] for f in files]
        m = min(len(t) for t in tr)
        a = np.stack([t[:m, 1] for t in tr]) * 1e3
        return tr[0][:m, 0], a.mean(0), a.std(0) / np.sqrt(len(tr))
    sets = (("real (unmasked), 10 seeds", sorted((DATA / "ft_runs").glob("roberta_real_s*.npz")), C["ft"]),
            ("pair-broken (unmasked), 10 seeds", sorted((DATA / "ft_runs").glob("roberta_shuf_s*.npz")), C["ctrl"]),
            ("real (masked), 5 seeds", sorted((DATA / "ft_confirm_runs").glob("mreal_s*.npz")), C["mft"]),
            ("pair-broken (masked), 5 seeds", sorted((DATA / "ft_confirm_runs").glob("mshuf_s*.npz")), "#bcbd22"))
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for lab, files, col in sets:
        # early-stopped runs keep their full trace of hold-out gains (all evaluated checkpoints)
        s, m, e = mean_trace(files)
        ax.plot(s, m, color=col, label=lab)
        ax.fill_between(s, m - e, m + e, color=col, alpha=0.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("training step (1962 = 6 epochs)")
    ax.set_ylabel("hold-out gain (x1e-3, standardised units)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Hold-out gain during training (mean +- s.e. over seeds)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_holdout_traces.png")
    plt.close(fig)


def fig_arms():
    ft = json.load(open(RES / "camef-direction-ft-v1/metrics.json"))
    cf = json.load(open(RES / "camef-direction-ft-confirm-v1/metrics.json"))
    arms = (("unmasked real", ft["roberta_real"], C["ft"]), ("unmasked broken (step 978)", cf["ushuf_step978"], C["ctrl"]),
            ("masked real", cf["mreal_early"], C["mft"]), ("masked broken (step 978)", cf["mshuf_step978"], "#dbdb8d"))
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=False)
    for ax, (h, t) in zip(axs, (("h0_agg", "same session"), ("h1_agg", "next session"))):
        for i, (lab, src, col) in enumerate(arms):
            for j, w in enumerate(("all", "A", "B")):
                g, lo, hi = rel_ci(src[h]["ci975"][w], "ci")
                x = j + (i - 1.5) * 0.19
                ax.bar(x, g, 0.18, color=col, label=lab if j == 0 else None)
                ax.errorbar(x, g, yerr=[[g - lo], [hi - g]], fmt="none", ecolor="k", lw=0.7, capsize=1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["2017-20", "2017-19 (A)", "2020 (B)"])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Aggregate targets, {t}")
        ax.set_ylabel("gain (% of MSE)")
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_arms_windows.png")
    plt.close(fig)


def fig_seeds():
    ft = json.load(open(RES / "camef-direction-ft-v1/metrics.json"))
    cf = json.load(open(RES / "camef-direction-ft-confirm-v1/metrics.json"))
    arms = (("unmasked real", ft["roberta_real"], C["ft"]), ("masked real", cf["mreal_early"], C["mft"]),
            ("unmasked broken", cf["ushuf_step978"], C["ctrl"]), ("masked broken", cf["mshuf_step978"], "#bcbd22"))
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
    rng = np.random.default_rng(0)
    for ax, (h, t) in zip(axs, (("h0_agg", "same session"), ("h1_agg", "next session"))):
        for i, (lab, src, col) in enumerate(arms):
            sc = src[h]["ci975"]["all"]["gain_rel"] / src[h]["ci975"]["all"]["gain"]
            v = np.array(src[h]["per_seed_gain"]) * sc * 100
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color=col, s=14)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="k", lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels([a[0].replace(" ", "\n") for a in arms], fontsize=7)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Single-seed gains, {t}")
        ax.set_ylabel("gain (% of MSE)")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_per_seed.png")
    plt.close(fig)


def decomposition():
    """Per-year and per-target gains of the unmasked 10-seed ensemble (point estimates, no intervals)."""
    import pandas as pd
    T = np.load(DATA / "direction_ft_targets.npz", allow_pickle=True)
    Y, B, vav, dates = T["Y"], T["B"], T["vav"], T["dates"]
    eid, esess, etrain = T["event_id"], T["event_session"], T["event_train"]
    ev = {e: i for i, e in enumerate(eid)}
    inv, n = ~etrain, len(dates)
    out = {}
    for name, files, key in (("unmasked real", sorted((DATA / "ft_runs").glob("roberta_real_s*.npz")), "val_pred"),
                             ("masked real", sorted((DATA / "ft_confirm_runs").glob("mreal_s*.npz")), "val_pred")):
        P = load(files, key, ev, len(eid))
        g = session_g(np.mean(P, 0), esess, n, inv)
        for hi in (0, 1):
            rows, _, _, per = diffs(Y, B, vav, g, hi, [0, 1, 2, 3])
            y, b = Y[rows, hi][:, :4], B[rows, hi][:, :4]
            e0 = (y - b) ** 2
            yr = pd.to_datetime(dates[rows]).year
            out[(name, hi)] = {"year": {int(k): float(per[yr == k].sum() / e0[yr == k].sum() * 100) for k in (2017, 2018, 2019, 2020)},
                               "target": {t: float(per[:, k].sum() / e0[:, k].sum() * 100) for k, t in enumerate(("2Y yield", "10Y yield", "log VIX", "market"))}}
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for hi, ax in ((0, axs[0]), (1, axs[1])):
        for i, (nm, col) in enumerate((("unmasked real", C["ft"]), ("masked real", C["mft"]))):
            ys = out[(nm, hi)]["year"]
            ax.bar(np.arange(4) + (i - 0.5) * 0.38, [ys[k] for k in (2017, 2018, 2019, 2020)], 0.36, color=col, label=nm)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["2017 (Q4)", "2018", "2019", "2020"])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("gain (% of MSE)")
        ax.set_title(f"Gain by year, {'same' if hi == 0 else 'next'} session")
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_by_year.png")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for hi, ax in ((0, axs[0]), (1, axs[1])):
        for i, (nm, col) in enumerate((("unmasked real", C["ft"]), ("masked real", C["mft"]))):
            tg = out[(nm, hi)]["target"]
            ax.bar(np.arange(4) + (i - 0.5) * 0.38, list(tg.values()), 0.36, color=col, label=nm)
        ax.set_xticks(range(4))
        ax.set_xticklabels(list(out[("unmasked real", hi)]["target"].keys()))
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("gain (% of that target's MSE)")
        ax.set_title(f"Gain by target, {'same' if hi == 0 else 'next'} session")
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig8_by_target.png")
    plt.close(fig)
    json.dump({f"{k[0]}|h{k[1]}": v for k, v in out.items()}, open(OUT.parent / "decomposition.json", "w"), indent=1)
    return out


def main():
    fig_extractor()
    rows = fig_forest()
    fig_profile()
    fig_arms()
    fig_seeds()
    json.dump([list(r) for r in rows], open(OUT.parent / "forest_rows.json", "w"), indent=1)
    try:
        fig_traces()
        dec = decomposition()
        print(json.dumps({f"{k[0]}|h{k[1]}": v for k, v in dec.items()}, indent=1))
    except Exception as e:  # local run files are required for these two figures
        print("skipped trace/decomposition figures:", e)
    for r in rows:
        print(f"{r[0]:62s} {r[1]:+6.2f} [{r[2]:+6.2f}, {r[3]:+6.2f}]")


if __name__ == "__main__":
    main()
