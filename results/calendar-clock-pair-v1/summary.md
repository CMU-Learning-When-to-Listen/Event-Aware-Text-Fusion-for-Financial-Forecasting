# Matched price clocks: no resolved development difference

Completed, owner Nicole, runtime source `67691df6bd28b951e1fb42db64d392d0acbb82ee`.
`none+Transformer128x4~none~none` with `SPX-PX6-CAL-GRID5-DEC-v1` and
`SPX-PX6-CAL-GRID5-EMB-v1` has nearly identical mean six-horizon development
score MAE. Including the latest completed origin bar has no resolved advantage
in this single-seed comparison. DEC has a small gain over Persistence, while
improvement over the fit-only TrainMedian remains uncertain. These findings
do not establish that prices contain no predictive information, and do not
identify the cause of earlier forecast shrinkage.

## Primary result and secondary references

The primary metric is mean MAE across six cumulative-return horizons (+5 to
+30 minutes), in basis points; the primary contrast is DEC versus EMB.
Positive gain means the first forecast has lower absolute error. Baseline
contrasts and individual horizons are secondary, without multiplicity adjustment.

| Forecast | Mean score MAE (bp) |
|---|---:|
| DEC | 10.43547688 |
| EMB | 10.43510955 |
| Persistence | 10.44948910 |
| TrainMedian fitted on fit only | 10.43978846 |

| Contrast | Mean gain (bp) | 5-date block 95% CI | 10-date block 95% CI |
|---|---:|---|---|
| DEC versus EMB (primary) | −0.00036733 | [−0.01187976, 0.01099119] | [−0.01183224, 0.01097989] |
| DEC versus Persistence | 0.01401222 | [0.00221760, 0.02645949] | [0.00239749, 0.02717685] |
| DEC versus TrainMedian | 0.00431158 | [−0.00869995, 0.01782548] | [−0.00915793, 0.01835048] |
| EMB versus TrainMedian | 0.00467891 | [−0.01331223, 0.02331203] | [−0.01391449, 0.02603345] |

[All horizon contrasts](comparison.csv) and [aggregate metrics](metrics.json)
retain exact values. The intervals use the existing `bootstrap_gain`:
2,000 circular moving-block resamples of ordered unique score dates, block
length 5 or 10 dates, seed23. Windows have equal weight. Each draw sums sampled
date-level gains and divides by sampled window counts. The mean-six-horizon
interval resamples each window's horizon-mean gain, rather than averaging
individual interval endpoints. Intervals condition on the development protocol
and do not account for prior research decisions or all attempted comparisons.

## Matched design and verified completion

Fit is the original-price start through 2015; select is 2016–2017; development
score is 2018 through original TRAIN_END (2019-05-22 14:05 ET inclusive bar
end). Counts are 144,244 / 36,032 / 24,855 windows, on 2,014 / 503 / 348 dates.
All 42 union-support bars remain within their fold; all fold-pair shared-bar
counts are zero. DEC and EMB anchors, targets and times match exactly.
All folds are in the former training period, which earlier project fits used;
this is not a new independent test. Original validation labels and market test
were not scored.

DEC observes j−34..j; EMB observes j−35..j−1. Both predict
10000×log(Close[j+s]/Close[j]), s=1..6. Strict XNYS calendar filtering and
expected-ordinal continuity remove illegal bars and missing-session support.
Bar-start ET remains an inference, not supplier confirmation. Position offsets
are actual UTC bar ends relative to decision time, preserving overnight/DST.
Fit-only input RMS is 60.46035 (DEC) / 60.62928 (EMB); this input-normalization
change belongs to the clock-definition effect. Fit-only per-horizon target RMS
and TrainMedian are identical across clocks.

The fixed four-layer width128 shared-query Transformer uses dropout0.1,
FP32 parameters with BF16 autocast, minibatch2048, AdamW3e-4/weight_decay0.01,
clip1, a two-epoch example-count warmup and cosine schedule, and normalized
SmoothL1. Limits were 60 epochs or 1,800 optimizer-step seconds. Select mean
MAE chooses the earliest minimum; patience10 after at least10 complete epochs.
DEC selected epoch14 and stopped at24 (1,704 updates, 26.19 training seconds);
EMB selected19 and stopped29 (2,059 updates, 30.48 seconds). Both exited0,
with score evaluated once after restoring select-chosen weights. Total runner
wall times were38.87/44.72 seconds; peak allocated memory2,309,387,776 bytes
per run. All18 downloaded private files matched remote SHA256, source files
matched the fixed commit archive, and saved score/select MAE was recomputed.

![Fit objective and select MAE by epoch; circles mark selected epochs. Score is not shown or used for checkpoint choice.](learning-curves.png)

[Protocol](../../experiments/calendar-clock-pair-v1/README.md) records controls
and stopping rules; [provenance](provenance.json) records hashes and verification.
`plot.py` regenerates the figure from aggregate epoch curves in `metrics.json`.
Weights and per-window predictions remain private. Single-seed uncertainty,
correlated windows, prior date exposure and clock-specific scaling limit claims.
B03 is completed as a bounded diagnostic; further causal attribution remains open.
