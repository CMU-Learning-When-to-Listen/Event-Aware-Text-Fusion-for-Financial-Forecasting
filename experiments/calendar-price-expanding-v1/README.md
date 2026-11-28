# Fixed expanding chronological price references

Owner Nicole. **Completed November28,2026**, source
`3af6e48c9104b0c1d1f9707d39be4c02d862946c`, exit0.
See the [verified result](../../results/calendar-price-expanding-v1/summary.md).
Runner `scripts/run_calendar_expanding_price.py`. Metadata audit and internal
review preceded training. This is the CPU portion of C03; Transformer expansion
is a separate campaign.

Question: do fixed price-reference recipes show consistent relative performance
across three chronological development periods and observed volatility states?
The three periods are all historically exposed project development. They do not
constitute new independent tests. No favorable fold or subgroup is promoted.

## Unchanged information and expanding folds

Retain `SPX-PX6-CAL-GRID5-DEC-v1`:35observed OHLC bars, latest completed bar,
cumulative log-return targets at+5/+10/+15/+20/+25/+30minutes, existing anchor grid,
strict XNYS calendar and actual past bar-end UTC offsets. Targets are
10000×log(Close[j+s]/Close[j]).

| Outer fold | Fit | Inner select | Outer development score |
|---|---|---|---|
| outer2014_15 | 2008–2011 | 2012–2013 | 2014–2015 |
| outer2016_17 | 2008–2013 | 2014–2015 | 2016–2017 |
| outer2018_19 | 2008–2015 | 2016–2017 | 2018–2019-05-22 |

Use the full conservative42bar support j−35..j+6 to purge each fit/select/score
boundary. All support bars must stay inside that partition; pairwise shared
support counts within a fold and between outer score periods must be0.
Expanding fit periods intentionally overlap. Reusing an earlier outer score
period as a later fit/select period is chronological and does not make the
three fold estimates independent. The price loader upper remains TRAIN_END;
original validation or market-test labels are not computed.

## Fixed candidates and reuse

- `TrainMedian`: fit-only median return per horizon.
- `none+Ridge~none~none`: original140flattened OHLC features; StandardScaler
  fitted only on that outer fit. Alpha1/100/10,000 chosen only by its inner-select
  mean six-horizon MAE; tie chooses smaller alpha, no refit on select.
- `none+GBDT~none~none`, AugmentedGBDT-MAE: the unchanged167feature package
  in `calendar-price-features-v1`, own fit-only StandardScaler, absolute-error
  loss, six independent horizon estimators,100iterations,15leaves,minimum50
  rows/leaf,L2=1,learning rate0.1,early_stopping=False. No tuning or iteration
  selection. Other defaults and environment are recorded.

The first two outer folds fit only these fixed recipes and score once after
inner selection is finished. The third fold **must reuse** completed Ridge and
TrainMedian predictions from `calendar-price-baselines-v1` and AugmentedGBDT-MAE
predictions from `calendar-price-features-v1`. The runner checks identical
cohort audits, anchors and target arrays. It makes no third-fold estimator fit
or predict call. Recomputing saved-prediction metrics is verification, not a new
model evaluation or a second selection opportunity.

## Evidence and interpretation

Primary contrasts per fold are Ridge versus TrainMedian and AugmentedGBDT-MAE
versus TrainMedian; report all horizons and equal six-horizon mean MAE inbp.
Keep MSE secondary. Paired uncertainty uses2,000 circular5/10-date-block
bootstrap resamples with equal window weights. Intervals are unadjusted
exploratory evidence and do not account for all prior project decisions.

Before scoring, fix the volatility diagnostic: RMS observed Close increments
across adjacent5minute pairs in the35bar history, excluding longer gaps.
Compute tercile thresholds on each outer fit only and apply unchanged to
its outer score. Report low/middle/high counts, dates, MAE and relative gains;
do not select a candidate or calendar period from these descriptive groups.
Per-fold signs, effect sizes and uncertainty establish consistency or its
absence. Any pooled summary is secondary; do not disguise period disagreement
with only a pooled mean.

Private outputs retain score forecasts, target arrays, times, observed volatility,
first-two-fold weights/scalers, configs/audits, metrics and hashes. Public packs
contain only aggregates and provenance. CPU thread limit4; bounded wall limit
30minutes for the campaign. No GPU is required.

```sh
python scripts/run_calendar_expanding_price.py --prices LOCAL_FROZEN_CSV \
  --baseline PRIVATE_COMPLETED_DEC_BASELINE_FULL \
  --features PRIVATE_COMPLETED_DEC_FEATURE_FULL --out NEW_PRIVATE_OUTPUT \
  --code-commit EXACT_COMMIT
# --audit-only builds/checks all folds and metadata without estimator fitting.
python -m unittest discover -s tests -p test_calendar_expanding_price.py
```

Private namespace bootstrap may avoid unrelated optional GSFuse initialization;
record the environment detail and preserve all actual imported source bytes.
