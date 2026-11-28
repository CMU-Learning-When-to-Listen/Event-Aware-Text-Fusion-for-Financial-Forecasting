# Loss alignment helps this fixed tree package; gain over a constant remains unresolved

Completed, owner Nicole, runtime source `2d12173bb12eb4014d41bce377178e90e80b544e`.
The `SPX-PX6-CAL-GRID5-DEC-v1` comparison keeps observed35-bar histories,
anchors, chronological folds and tree settings fixed. Adding27 past-only
features to `none+GBDT~none~none` with squared-error loss does not resolve a
mean-MAE benefit. With those167 features fixed, changing training loss to
absolute error improves development MAE by0.030649bp relative to squared error.
However, the absolute-error candidate's gain over fit-only TrainMedian is
only0.005764bp, and its paired interval crosses zero. This does not establish
useful dynamic price-prediction information.

## Fixed development comparison

Mean MAE inbp over six cumulative-return horizons +5/+10/+15/+20/+25/+30minutes.
No estimator, iteration or feature choice used select or score in this experiment.
The Raw140 reference is reused from `calendar-price-baselines-v1`.

| Forecast | Fit MAE (bp) | Select MAE (bp) | Score MAE (bp) |
|---|---:|---:|---:|
| Raw140 GBDT · squared error | 12.31175503 | 6.63656270 | 10.46162199 |
| Augmented167 GBDT · squared error | 12.19453710 | 6.63554090 | 10.46467388 |
| Augmented167 GBDT · absolute error | 12.29161786 | 6.62165190 | 10.43402451 |
| CalendarMedian | 12.58280719 | 6.63998452 | 10.44917926 |
| TrainMedian | 12.59115955 | 6.62630260 | 10.43978846 |
| Persistence | 12.59730812 | 6.63803388 | 10.44948910 |

| Contrast | Role | Gain (bp), positive favors first | 10-date-block95% CI |
|---|---|---:|---|
| CalendarMedian_vs_TrainMedian | primary_calendar | -0.00939080 | [-0.01720851, -0.00146853] |
| feature_gbdt_mae_vs_TrainMedian | secondary | 0.00576395 | [-0.00906768, 0.02211196] |
| feature_gbdt_mae_vs_feature_gbdt_mse | primary_loss | 0.03064937 | [0.00515357, 0.06612507] |
| feature_gbdt_mse_vs_TrainMedian | secondary | -0.02488542 | [-0.05159434, -0.00604965] |
| feature_gbdt_mse_vs_raw_gbdt_mse | primary_feature_package | -0.00305189 | [-0.02553062, 0.01247366] |

[Aggregate metrics](metrics.json) and [paired contrasts](comparison.csv) retain
all horizons and both5/10-date-block intervals. Intervals use2,000 circular
moving-block resamples of ordered unique dates, equal window weights and each
window's six-horizon mean error difference. They are unadjusted exploratory
intervals conditional on this fixed comparison; score has already been inspected
in earlier project work.

![Horizon MAEs and paired feature/loss contrasts: feature-package interval crosses zero; MAE-versus-MSE loss gain is positive; MAE-versus-fit-median interval crosses zero.](feature-loss-comparison.png)

## Interpretation and next decision

The feature package lowers fit MAE substantially under squared-error training
(12.19454 versus12.31175bp for raw features), while mean score MAE changes from
10.46162 to10.46467bp. Thus improved fit from this package does not translate
into a resolved chronological development advantage. Because27 features were
added together, this comparison cannot attribute behavior to any single feature.

The absolute-error tree arm has lower select and score MAE than the same-feature
squared-error arm, despite higher fit MAE. This is evidence that training loss
can change development behavior under a fixed budget; it does not establish
convergence or prove the same effect for a Transformer. The separate
Transformer objective comparison remains necessary.

CalendarMedian fits65weekday×30-minute cells and13time-only fallback cells.
All24,855score windows use a sufficiently populated weekday×time cell; no
fallback was used. Its score MAE exceeds the global fit median by0.009391bp.
Conditioning the median on this calendar partition therefore does not explain
the missing price advantage in this fixed reference. It is not evidence that
all calendar conditioning fails.

The absolute-error GBDT's mean-MAE point gain over TrainMedian is about0.055%,
with uncertainty spanning zero. Do not promote it as a successful price backbone
or choose a favorable horizon/subgroup after inspecting score. Continue the
predeclared Transformer optimization/input-sensitivity checks and expanding
chronological validation; keep independent text/metadata probes moving in parallel.

## Inputs, controls and verified execution

`none+GBDT~none~none` Raw140 and Augmented167 variants use the identical existing
DEC cohort. Fit144,244windows/2,014dates through2015; select36,032/503 in2016–2017;
score24,855/348 in2018–2019-05-22. Union-support shared bars across folds are0.
All dates were part of the project's former training era; this is exploratory
development, not independent confirmation. No original validation or market-test
labels were computed.

Augmented167 retains the original140normalized OHLC values and adds decision-time
sine/cosine and weekday indicators, close changes across1/3/6/12/34observed
intervals, trailing observed ranges, intraday close-increment RMS and actual
history gap features. Intraday RMS excludes pairs whose elapsed time differs
from5minutes. All features use only the35observed bars, existing past bar-end
offsets and decision calendar. StandardScaler is fitted on fit only; no target
scale is fitted. See the [fixed protocol](../../experiments/calendar-price-features-v1/README.md)
for all27definitions and CalendarMedian's fixed count50fallback rule.

Both tree arms use six independent HistGradientBoostingRegressors,100iterations,
15leaves,minimum50rows/leaf,L2=1,learning rate0.1,and no internal early stopping.
Only loss changes between the two augmented arms. Fixed iterations are a bounded
recipe, not proof of convergence. Four CPU threads; runner47.87s,wrapper51.31s,
exit0. The feature audit and five focused hand-computed/isolation tests passed.

Private source-preserving namespace bootstrap bypassed optional unrelated GSFuse
package initialization. All source and artifact hashes match. Saved weights
reloaded successfully and reproduced both new tree forecasts and CalendarMedian.
Raw-reference score predictions, labels and anchor times match exactly; cohort
reconstruction also matches exactly. MAE and MSE were recomputed from saved
predictions. [Provenance](provenance.json) retains these verification limits.
Raw prices, weights and per-window predictions remain private. `plot.py`
regenerates the figure from aggregate metrics only.
