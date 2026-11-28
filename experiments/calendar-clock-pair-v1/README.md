# Matched calendar price-clock development experiment

Status: completed on November 28, 2026; both executions exited0. Runtime source
`67691df6bd28b951e1fb42db64d392d0acbb82ee`. See [verified results](../../results/calendar-clock-pair-v1/summary.md): no resolved DEC/EMB difference; small DEC gain versus Persistence but uncertain gain versus TrainMedian. This is a bounded development diagnostic, not a causal root finding.
Owner: Nicole. Architecture: `none+Transformer128x4~none~none`.
Cohorts: `SPX-PX6-CAL-GRID5-DEC-v1` and `SPX-PX6-CAL-GRID5-EMB-v1`.

Question: does including the latest completed origin bar improve six-horizon
price forecasts under matched calendar-valid anchors and targets? DEC observes
j-34..j; EMB observes j-35..j-1. Both use log OHLC relative to their own last
observed Close, with real UTC bar-end offsets relative to decision j+5min.
Overnight and DST gaps remain actual elapsed minutes. Bar-start ET is inferred,
not vendor confirmed. The clock-specific fit-history RMS changes with the
input definition and is part of the measured clock effect.

## Locked development folds

- Fit: complete joint support from the first available bar through 2015-12-31.
- Select: complete joint support within [2016-01-01, 2018-01-01).
- Score: complete joint support from 2018-01-01 through original TRAIN_END,
  2019-05-22 14:05 ET (inclusive bar end).

All three folds belong to the former training period; score is a development
fold, not an independent test. No original-validation labels or market-test
labels are constructed. `load_calendar_prices(upper=TRAIN_END)` reads frozen
CSV chunks as strings, immediately filters by bar end, and only then converts
retained, calendar-legal OHLC to numbers. The full file is hashed; the unsorted
file requires scanning all chunks. Every 42-bar union support j-35..j+6 must
have consecutive expected XNYS ordinals and stay inside one fold. Overnight,
weekend and holiday transitions are legitimate; missing entire sessions,
missing opening bars and intraday gaps break support. Targets must remain
intraday and represent +5/+10/+15/+20/+25/+30 minutes from origin Close.

## Fixed fit and selection

Both clocks use seed 0 and identical anchors, target arrays, target scales,
initial architecture and shuffled sample order. Fit-history scalar RMS and
per-horizon target RMS are computed on fit only; target median is fit only.
Source, frozen-price, per-fold anchor and target hashes are recorded.

Width128/depth4/heads4/FFN512, one shared 128-parameter query, six future
positions, shared linear readout, dropout .1. FP32 parameters and optimizer
state with BF16 CUDA autocast; AdamW lr3e-4, weight decay .01, clipping1.
Minibatch2048, final short batch retained, every fit window once per epoch.
The original normalized mean SmoothL1 objective is retained to isolate clock;
raw-bp MAE objective alignment is a separate proposed experiment.

Warmup covers exactly two fit epochs in examples seen, then cosine decays to
3e-5 at 60 epochs; no update-count schedule. Stop at 60 epochs, 1800 cumulative
optimizer-step seconds, or at least 10 completed epochs followed by 10
consecutive select non-improvements. Timing excludes evaluation and IO; total
wall time is recorded separately. A final batch may cross the time limit.
Each complete epoch evaluates all fit/select windows with dropout disabled.
Choose lowest select mean six-horizon bp MAE, earliest epoch wins ties.
Partial epochs never select weights; absence of any complete epoch fails
before score access. Score is evaluated once after restoring best weights.
Persistence and fit-median baselines are reported per horizon and in mean.

## Execution interface

Run separately for `--clock decision` and `--clock embargo`, with distinct
private output directories and the same frozen price path and source commit:

```sh
PYTHONPATH=. python scripts/run_calendar_clock_pair.py \
  --clock decision --prices "$FROZEN_PRICES" --out "$DEC_OUTPUT" \
  --code-commit "$SOURCE_COMMIT"
```

`--audit-only` constructs the three permitted folds and emits aggregate
configuration without requiring a GPU. `--resume` requires an unfinished
output directory, identical source/config/data provenance and a durable
`resume-last.pt`. Completed outputs and runs with a `score-started.json` marker refuse resume
to prevent score re-evaluation. A scoring interruption requires explicit manual
recovery of existing private artifacts, not another automatic scoring pass. The execution requires exactly one visible GPU; there is no
batch substitution or GPU submission in the runner.

## Artifacts and recovery

Aggregate `config.json` and `metrics.json` contain configuration, source/data
hashes, fold support audit, counts, scales, parameter count, selection,
metrics, runtime, peak memory and limitations; no private absolute paths.
`optimizer-steps.csv` records every step's loss, gradient norm before clipping,
LR, batch size, examples and elapsed time. `learning-curves.csv` records
complete-epoch fit normalized SmoothL1, fit bp MAE and select bp MAE for all
six horizons. Resume and best checkpoints use atomic file replacement.

Private `best.pt` stores exact selected weights/scales/config.
`resume-last.pt` stores last complete-epoch state (and a time-budget partial
state), optimizer, permutation/cursor, examples, random states, accumulated
time, prior peak memory, curves and selected checkpoint. Resume removes step
rows newer than its durable state and restores the corresponding best weights.
Resume a pre-completion interruption only; the original time budget persists.
Private `private-select-predictions.npz` and `private-score-predictions.npz`
contain per-window predictions, targets and anchor times. Keep these and
checkpoints on private compute storage; only aggregate evidence is publishable.
Overlapping windows are correlated, and this single-seed development pair
cannot establish generality or an independent-test improvement.
