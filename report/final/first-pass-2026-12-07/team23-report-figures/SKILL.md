---
name: team23-report-figures
description: Create consistent scientific figures for Team 23's Learning When to Listen report, using the team's evidence conventions and its Co-Me-inspired visual style. Use for new or revised plots, ablations, method diagrams, and figure captions.
---

# Team 23 report figures

Make one scientific claim legible per figure. Match the existing figure pack before introducing a new visual vocabulary. This skill controls visual style and evidence presentation; it does not authorize experiments, opening reserved test outcomes, or publishing files.

## Visual reference

Nicole chose [Co-Me, arXiv:2511.14751v2](https://arxiv.org/pdf/2511.14751v2) as the visual reference. All 13 PDF pages were inspected on December 7, 2026. Useful examples: method diagrams on pp. 3–5; aligned tables on pp. 6–7; scaling and tradeoff curves on p. 7; stacked runtime bars on p. 8; matched qualitative examples on p. 11; failure examples, training curves and ablations on p. 12; a logarithmic tradeoff axis on p. 13. Pages 2, 9 and 10 contain prose or references rather than additional plots.

Adapt these principles rather than copying the paper's scientific content: white background, light dashed grid, thin strokes, small distinguishable markers, compact unboxed legends, consistent subplot geometry, short panel labels and captions that state the comparison. The exact colors below are the Team 23 palette, not colors sampled from the reference.

## Stable visual vocabulary

Use these colors consistently across the report, code and later teammate figures:

| Meaning | Color | Hex | Marker |
|---|---|---|---|
| Price path, principal reference, fitting curve | Muted blue | `#4C78A8` | circle |
| Text branch, primary challenger, selection curve | Burnt orange | `#D2693C` | square |
| Metadata or second reference family | Olive | `#7C865C` | triangle |
| Persistence, neutral/disabled component | Slate gray | `#65717E` | diamond |
| Body text | Dark slate | `#263445` | — |
| Grid | Pale gray | `#E6EBF0` | — |

Colors describe roles inside a figure. Label a fitting/selection figure explicitly so blue/orange are not mistaken for price/text. Use line style or markers as a second cue; do not rely on red–green distinctions. Preserve the mapping when reordering panels.

At the intended print size: labels 8–10 pt, ticks and legend 7–9 pt, panel title 9–11 pt; never fix overcrowding by shrinking below 7 pt. Standard widths: 3.35 inches for one column, 7.0 inches for two columns. The supplied handoff previews are wider for Google Docs; regenerate at final paper width and inspect. Use DejaVu Sans or Arial consistently. Use a serif typeface only for manuscript text, not inside some arbitrary plots.

Keep top/right spines hidden. Use 0.6–0.8 pt axis lines, 1.2–1.8 pt data lines, and 3–5 pt markers at final size. Label actual units, for example `20/30-minute MAE (bp) ↓`. Prefer direct labels when there are at most three series; otherwise use a compact legend outside the data. Leave space for annotations. Do not put long caveats or source URLs inside plot axes; put them in the caption and source table.

## Choose the plot for the evidence

- Paired model comparison: dot-and-whisker plot of **reference MAE minus candidate MAE**, with a labeled zero line and the uncertainty method in the caption. Positive favors candidate. Do not invent independent per-model error bars from a paired interval.
- Training: display actual saved checkpoints. If only first/last checkpoints are available, use an endpoint comparison and state that connecting segments are guides; do not synthesize intermediate learning curves. Label fit and selection periods, sample counts, update axis, and selected checkpoint. Any smoothing must be disclosed, as in Co-Me's supplementary curve.
- Ablation: use matched samples, source metrics, and a fixed order. Separate multi-factor packages from isolated component changes. A small table can be better than a plot of nearly identical bars.
- Different cohorts/tasks: separate panels with visible sample and metric labels. The 140-step all-OHLC news score, daily-yield pilot, and 20/30-minute Fed Close-return score must never share an unlabeled leaderboard.
- Architecture: align modules and arrows; show input/output shapes, what is frozen at each stage, and where the change enters. Keep the central signal path obvious. Use gray/outlined treatment for inactive components.
- Qualitative/failure examples: use the same event, crop, scales, and target interval for each candidate. State how examples were chosen. Do not select only visually favorable events after inspecting outcomes.

Bars start at zero. A cropped dot-plot axis is allowed when its bounds and scale are obvious. Log axes require positive data and explicit tick labels. No 3D effects, rainbow palettes, gradients, decorative shadows, or dual y-axes for unrelated quantities.

## Evidence contract

Before plotting, record the source path and commit, architecture/run ID, cohort, fit/selection/score split, number of documents and independent dates, metric definition, weighting unit, and exact uncertainty method. Store raw plotted values alongside the image. Reuse already published aggregates; a figure request is not permission to fit or evaluate new models.

For this project:

- One release instant has total weight one; paragraphs and duplicate reports are not independent event outcomes.
- Development was repeatedly inspected. Label those results `reused development` or `selection`, never `independent test`.
- The final 142-document comparison has 132 instants and 119 dates. The frozen 2026 check has eight dates and remains conditional on source availability. Do not substitute 149 or 170 for those counts.
- Selected metadata/text corrections of zero imply equal predictions by construction. A `[0,0]` contrast interval is not evidence that language has no information.
- Keep 5-date/10-date intervals and percentile/BASIC methods distinct. Do not manufacture a missing 10-date interval for eight dates, mix bootstrap samples across studies, or portray an unadjusted development interval as confirmation.
- Source audit completeness does not certify the historical text version. A gate near one half, highly similar embeddings, or a falling fitting curve does not by itself establish the mechanism of failure.

Use short display labels, with exact repository IDs in captions or an adjacent key. All output paths and links must exist. Do not disclose private checkpoints, account details, or raw licensed inputs in a shareable pack.

## Reusable script and delivery

The accompanying `scripts/plot_style.py` supplies `apply_style`, `COLORS`, and `save_figure`, plus a paired-effect CSV renderer:

```sh
python scripts/plot_style.py --input assets/example-effects.csv --out-prefix output/example-effects
```

CSV columns: `label,gain_bp,ci_low,ci_high,cohort,method,source`. All three numerical fields must be finite and `ci_low <= gain_bp <= ci_high`. Preserve the paired units. The example contains existing Team 23 aggregate results; it does not run an experiment. If this SKILL.md was downloaded alone, the style and evidence rules above remain usable; download the full ZIP to obtain the helper and example.

Export vector PDF and editable SVG, plus a white-background PNG at 300 dpi or higher. Save plotted CSV/JSON and the generating script. Inspect the full figure and its final-size render for clipped labels, overlapping captions, lost markers and unreadable legends. Recheck numerical agreement with the source after any edit. A contact sheet is a first pass, not a substitute for inspecting each final panel. Keep the source figure numbers independent of report numbering so teammates can reorder the manuscript.

For this handoff, place requested outputs in Nicole's [04 Final Report folder](https://drive.google.com/drive/folders/1GwXDcZguYZZAmyY1-kELIoBrvE4wN7NN). For a later task, honor the user's current destination rather than assuming this folder.
