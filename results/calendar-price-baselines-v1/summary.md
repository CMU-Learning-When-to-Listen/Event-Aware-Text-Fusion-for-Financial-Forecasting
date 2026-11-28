# Fixed price references do not improve over the training median

Completed, owner Nicole. `none+Ridge~none~none` and `none+GBDT~none~none`
were trained on `SPX-PX6-CAL-GRID5-DEC-v1` and
`SPX-PX6-CAL-GRID5-EMB-v1` using the same purged development folds as
`calendar-clock-pair-v1`. Both references have higher development-score MAE
than the fit-only TrainMedian. The four-layer Transformer is better than
these two references, but its gain over TrainMedian remains unresolved.
This bounded comparison does not establish that price history has no predictive
information or that all tree/linear estimators fail.

## Six-horizon development MAE

Mean MAE over cumulative-return horizons +5/+10/+15/+20/+25/+30 minutes,
in basis points. Same score windows and target definition across rows.

| Forecast | DEC MAE (bp) | EMB MAE (bp) |
|---|---:|---:|
| `Persistence` | 10.44948910 | 10.44948910 |
| `TrainMedian` | 10.43978846 | 10.43978846 |
| `none+Transformer128x4~none~none` | 10.43547688 | 10.43510955 |
| `none+Ridge~none~none` | 10.46257309 | 10.46180777 |
| `none+GBDT~none~none` | 10.46162199 | 10.45418927 |

| Clock | Contrast | Gain (bp), positive favors first | 10-date-block 95% CI |
|---|---|---:|---|
| decision | ridge_vs_trainMedian | -0.02278463 | [-0.03578267, -0.01013109] |
| decision | gbdt_vs_trainMedian | -0.02183354 | [-0.03295192, -0.01042380] |
| decision | Transformer_vs_trainMedian | 0.00431158 | [-0.00915793, 0.01835048] |
| embargo | ridge_vs_trainMedian | -0.02201931 | [-0.03394517, -0.01075333] |
| embargo | gbdt_vs_trainMedian | -0.01440081 | [-0.02689105, -0.00266534] |
| embargo | Transformer_vs_trainMedian | 0.00467891 | [-0.01391449, 0.02603345] |

[Full metrics](metrics.json), [paired contrasts](comparison.csv), and
[fixed diagnostic groups](groups.csv) retain all horizons and absolute values.
Intervals use 2,000 circular moving-block resamples of ordered score dates,
block lengths five and ten dates, equal window weights, and each window's
six-horizon mean loss difference. Intervals are exploratory and unadjusted
for multiple contrasts or earlier project selection.

![Paired MAE gains of Ridge, GBDT and Transformer over fit-only median for both clocks; the Transformer intervals cross zero while Ridge and GBDT are worse.](paired-gains.png)

## What the comparison diagnoses

Both Ridge comparisons select alpha10,000 using only the select fold. GBDT
reduces fit MAE from12.59116bp (TrainMedian) to12.31175/12.32352bp (DEC/EMB),
but select and score MAE are higher than TrainMedian. These observations show
fit reduction without a corresponding development advantage in this fixed
recipe. They do not identify whether the main limitation is weak conditional
signal, regime change, feature choice, squared-error training, or regularization.
Ridge also fails to improve MAE in these folds; it is not evidence of a missing
nonlinear layer in the Transformer.

The time split has a large realized error-scale difference: TrainMedian MAE is
12.59116bp on fit,6.62630bp on select, and10.43979bp on score. This is consistent
with substantial regime/volatility variation and makes chronological replication
more informative than another capacity-only sweep. It does not by itself prove
a causal explanation for failed generalization.

Fixed score diagnostics use year, decision-time bins (before11:00,11:00–14:00,
and14:00 onward ET), and past volatility terciles. Volatility is the RMS of
close increments between five-minute pairs in the35 observed bars, excluding
overnight pairs. Thresholds are fitted only on fit and separately per clock:
DEC5.56825/9.18451bp; EMB5.57407/9.19165bp. Subgroups are descriptive, were not
used to choose estimators, and do not change the next model configuration.
In2018 the Transformer has lower MAE than TrainMedian; in2019 it has higher
MAE. Aggregate gain therefore does not establish a stable temporal benefit.

## Fixed protocol and verification

Fit: original-price start through2015,144,244 windows/2,014 dates.
Select:2016–2017,36,032/503. Score:2018 through2019-05-22,24,855/348.
Union-support purging leaves zero shared bars between folds. All folds belong
to the former training period used earlier in the project; score is development,
not independent final confirmation. Original validation and market test were not
scored.

Features are140 flattened OHLC-history values, with StandardScaler fitted on
fit only. Ridge alpha1/100/10,000 is chosen by select mean six-horizon MAE,
without refitting. GBDT uses six fixed HistGradientBoostingRegressors,100
iterations,15 leaves,minimum50 rows/leaf,L2=1,learning rate0.1,and no internal
early stopping. Both train with squared error; this is not an MAE-aligned
comparison. Four CPU threads, runtime20.63s DEC/18.86s EMB; both exit0.

All local artifact checksums and runtime source hashes match. Saved baseline
MAEs/MSEs and select-only Ridge choice were independently recomputed. Anchors,
fold-support definitions and frozen price hash match the Transformer run exactly.
NumPy1 local versus NumPy2 remote log evaluation changes score targets by at
most2.84e-14bp; target arrays agree within absolute1e-12bp, rather than byte
identity. Comparisons use one local target array for all forecasts. A private
namespace bootstrap bypassed unrelated optional GSFuse package initialization
that was blocked on local iCloud placeholders; the actual Transformer module,
fold builder and baseline runner source were unchanged.

[Protocol](../../experiments/calendar-price-baselines-v1/README.md) and
[provenance](provenance.json) retain configuration and verification boundaries.
Private weights, raw prices and per-window forecasts stay outside public Git.
`plot.py` regenerates both figures from aggregate metrics alone.

The next evidence needed is input-sensitivity and MAE-aligned optimization checks,
then expanding chronological comparisons and independent text/metadata probes.
No further architecture expansion is justified by this result alone.
