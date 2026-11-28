# Expanding chronology does not establish a stable price advantage

Completed, owner Nicole, source `3af6e48c9104b0c1d1f9707d39be4c02d862946c`.
Fixed `none+Ridge~none~none` and augmented-feature absolute-error
`none+GBDT~none~none` references were compared across three expanding
`SPX-PX6-CAL-GRID5-DEC-v1` development periods. Ridge trails the fit-only
TrainMedian in all three periods. AugmentedGBDT-MAE trails it in2014–2015,
is unresolved in2016–2017, and retains only an unresolved small positive point
gain in2018–May2019. The earlier late-period point gain therefore does not
establish a stable chronological benefit.

## All outer periods are reported

Mean six-horizon cumulative-return MAE in basis points; horizons+5to+30minutes.
The third period's completed forecasts are reused without refitting or prediction.

| Outer development period | TrainMedian | Ridge | AugmentedGBDT-MAE |
|---|---:|---:|---:|
| 2014–2015 | 8.49357598 | 8.51158942 | 8.52867468 |
| 2016–2017 | 6.62630707 | 6.65382612 | 6.62898627 |
| 2018–May2019 (reused) | 10.43978846 | 10.46257309 | 10.43402451 |

| Period | Candidate versus TrainMedian | Gain (bp), positive favors candidate | 10-date-block95% CI |
|---|---|---:|---|
| 2014–2015 | AugmentedGBDT-MAE | -0.03509869 | [-0.05319266, -0.01745019] |
| 2014–2015 | Ridge | -0.01801344 | [-0.03387175, -0.00314282] |
| 2016–2017 | AugmentedGBDT-MAE | -0.00267919 | [-0.01377235, 0.00918846] |
| 2016–2017 | Ridge | -0.02751905 | [-0.03686613, -0.01838292] |
| 2018–May2019 (reused) | AugmentedGBDT-MAE | 0.00576395 | [-0.00906768, 0.02211196] |
| 2018–May2019 (reused) | Ridge | -0.02278463 | [-0.03578267, -0.01013109] |

![All three periods' paired10-date-block MAE intervals: Ridge is below zero in every period; augmented MAE GBDT is negative in2014–2015 and unresolved in the next two.](chronological-gains.png)

The secondary window-weighted pooled point gains are−0.022769bp for Ridge and
−0.012576bp for AugmentedGBDT-MAE. These averages are descriptive and do not
replace the per-period contrasts; expanding fit periods overlap and old project
decisions have already used these dates. No independent confirmation is claimed.

## Observed-volatility diagnostic

Thresholds are separately fitted on each outer fit: terciles of RMS observed
Close increments across5minute pairs in the existing35bar history. Longer gaps
are excluded from this RMS. No future realized volatility defines a feature or
bin. Counts and gains for all three groups are retained, with no group selection.

| Period | Past-volatility group | Score windows | AugmentedGBDT-MAE gain over TrainMedian (bp) |
|---|---|---:|---:|
| 2014–2015 | high | 1,390 | -0.032705 |
| 2014–2015 | low | 28,203 | -0.044433 |
| 2014–2015 | middle | 6,480 | 0.005016 |
| 2016–2017 | high | 2,079 | 0.056369 |
| 2016–2017 | low | 28,966 | -0.007822 |
| 2016–2017 | middle | 4,987 | 0.002577 |
| 2018–May2019 (reused) | high | 6,573 | 0.025917 |
| 2018–May2019 (reused) | low | 10,785 | -0.000447 |
| 2018–May2019 (reused) | middle | 7,497 | -0.002971 |

![All low/middle/high past-volatility groups for both candidates and all periods, showing descriptive MAE gain over the training median without promoting a subgroup winner.](volatility-gains.png)

Group scores are descriptive and have no subgroup-specific promotion rule.
Different error scales across periods are expected under changing volatility;
a small MAE point gain in one period is insufficient evidence of stable dynamic
price information. This result also cannot prove that the existing histories
contain no useful signal or exhaust all price architectures.

## Fixed training and temporal support

| Outer period | Fit window/date count | Inner-select count | Outer-score count |
|---|---|---|---|
| 2014–2015 | 72,208/1,008 (2008–2011) | 35,893/502 (2012–2013) | 36,073/504 |
| 2016–2017 | 108,136/1,510 (2008–2013) | 36,073/504 (2014–2015) | 36,032/503 |
| 2018–May2019 | 144,244/2,014 (2008–2015) | 36,032/503 (2016–2017) | 24,855/348 |

All complete42bar union supports are purged at each fit/select/score boundary.
Within-fold shared support and between-outer-score shared support are0.
Expanding fit sets intentionally overlap. All these dates belong to the former
training era and have been exposed to prior project development; this is an
expanding development comparison, not new independent tests. Original validation
and market-test labels were not computed.

Ridge uses the original140OHLC features with a fit-only StandardScaler and
alpha1/100/10,000 selected only by inner-select mean six-horizon MAE. All three
folds choose10,000; none refit on select. AugmentedGBDT-MAE uses the unchanged
167feature package, its own fit-only scaler, absolute-error loss, six independent
100iteration trees,15leaves,minimum50rows/leaf,L2=1,learning rate0.1,and no
internal early stopping. Settings are fixed; no fold-specific tuning or chosen
iteration. TrainMedian is fitted separately to each outer fit.

The first two folds perform the declared training and one initial score pass.
The third copies exact saved Ridge/TrainMedian arrays from
`calendar-price-baselines-v1` and AugmentedGBDT-MAE arrays from
`calendar-price-features-v1`; it makes0estimator fits and0predict calls.
Recomputing metrics from those arrays is verification only.

## Verification and limits

Two support-isolation/reuse tests and the real metadata audit passed. Runtime
completed exit0 in48.44wrapper seconds. Private source-preserving namespace
bootstrap skipped unrelated optional GSFuse initialization. Source and private
artifact hashes match; all cohorts, targets, anchors, observed volatility and
score/group metrics were rebuilt and checked exactly. First-two-fold scaler
means/sample counts were independently checked against fit-only features;
Ridge choices were reproduced from inner-select metrics. First-two weights
reloaded and reproduced score predictions as a verification replay, with no
candidate change. The third fold's saved arrays matched exactly and remained
unfitted. [Provenance](provenance.json), [metrics](metrics.json),
[paired comparisons](comparison.csv), and [volatility groups](volatility-groups.csv)
retain exact evidence. [Protocol](../../experiments/calendar-price-expanding-v1/README.md)
records the predeclared definitions. `plot.py` uses public aggregate metrics only.

Paired intervals use2,000 circular date-block resamples at block lengths5and10,
equal window weights and equal six-horizon loss differences. They are exploratory,
unadjusted, and conditional on fixed recipes and prior project exposure.
Raw prices, per-window forecasts and weights remain private. No positive
price-prediction conclusion or final-test clearance follows from this run.
