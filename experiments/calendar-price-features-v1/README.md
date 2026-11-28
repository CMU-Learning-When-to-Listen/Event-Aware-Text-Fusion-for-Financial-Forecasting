# Fixed observed-price features and aligned tree loss

Owner Nicole. **Completed November28,2026**, source
`2d12173bb12eb4014d41bce377178e90e80b544e`, exit0.
See the [verified result](../../results/calendar-price-features-v1/summary.md).
Source runner `scripts/run_calendar_price_features.py`; fixed definitions were
reviewed before training and the single development score pass.
This is C02's first bounded package. It preserves the35 observed bars and
the exact DEC cohort `SPX-PX6-CAL-GRID5-DEC-v1`. No new price period, longer
history, changed anchor or changed target is introduced.

Question1: does a fixed derived-feature package improve over the completed
140-feature `none+GBDT~none~none` squared-error reference? Question2: with
that augmented package fixed, does absolute-error training improve six-horizon
MAE relative to squared-error training? These are separate contrasts; an
improvement cannot identify which individual added feature caused it.

## Fixed comparisons

1. Reuse `calendar-price-baselines-v1` DEC `none+GBDT~none~none` predictions,
   with140 flattened normalized OHLC values and squared-error training.
2. Train `none+GBDT~none~none` with the original140 plus27 derived features,
   same squared-error objective and identical tree settings.
3. Train the same167-feature `none+GBDT~none~none` with absolute-error loss,
   retaining all other settings. No hyperparameter or checkpoint selection.
4. Fit `CalendarMedian` on weekday×fixed30-minute decision-time cells. If a
   cell has fewer than50 fit windows, fall back to a time-only cell with at
   least50 fit windows, otherwise the global fit median. No validation labels
   or evaluation-dependent cell counts enter this estimator.
5. Report fit-only `TrainMedian` and zero-return `Persistence` on the same rows.

Each tree arm has six independent HistGradientBoostingRegressors,100iterations,
15leaves,minimum50rows/leaf,L2=1,learning rate0.1,and early_stopping=False.
Fixed iteration count is a budget; it does not prove convergence. Resolved
library defaults, versions, thread limit4 and source hashes are recorded.

## Exactly27 added features

All prices come from the existing35 observed bars. Values are already
10000×log(OHLC/last_observed_Close); differences therefore represent log changes
in basis points. The original140 features are retained as an unchanged prefix.

- Decision-time minute sine/cosine (period1440minutes), plus five weekday
  indicators:7features. Decision time is anchor_start+5minutes, naive ET.
- Latest observed Close minus Close1/3/6/12/34 observed intervals earlier:
  5features. These may include an overnight change; actual gaps are supplied.
- Max observed High minus min observed Low in trailing1/3/6/12/35bars:
  5features, plus mean and maximum per-bar High−Low over35bars:2features.
- RMS close increments over trailing1/3/6/12/34 observed intervals:5features.
  Only pairs exactly5minutes apart enter this intraday volatility. If no such
  pair exists in that trailing slice, the value is0; it is not an overnight
  volatility estimate.
- Maximum observed time gap, latest observed time gap, and indicator of any
  gap greater than5minutes:3features. Gaps use existing actual bar-end UTC
  offsets, including overnight/DST elapsed time.

The feature API accepts only history `[N,4,35]`,35 availability offsets ending
at0, and anchor times. Future offsets, nonfinite inputs, inconsistent shapes,
and decisions outside weekday regular-hour bounds fail. The upstream strict
calendar loader enforces actual sessions. No target is accepted. StandardScaler is fitted
only on fit and reused for select and score, matching the prior GBDT pipeline.
No evaluation statistics determine transforms or feature thresholds.

## Same chronological development folds

Reuse the strict-calendar loader with upper=TRAIN_END and existing union-support
purging: fit144,244windows/2,014dates through2015; select36,032/503 in2016–2017;
score24,855/348 in2018–2019-05-22. Cross-fold shared-bar count must remain0.
No original validation or market-test targets are computed. The earlier project
used these periods and score has already been inspected; all new score contrasts
are exploratory development, not independent confirmation.

No configuration is chosen from select or score. All estimators are fixed before
the one score pass; fit/select/score MAE and MSE are reported separately. Reused
raw-GBDT reference anchors and labels must match exactly in this local environment.
Primary diagnostics are augmented-MSE versus raw-MSE, augmented-MAE versus
augmented-MSE, and CalendarMedian versus TrainMedian. Report absolute gain inbp
and paired5/10-date-block intervals (2,000 resamples, equal window weight and
equal six-horizon mean); interpret intervals as unadjusted exploratory evidence.
No group-specific winner is promoted from this score.

Full140-bar multiscale inputs are outside this experiment because they require
a newly versioned cohort and fresh support audit. Optional modern pretrained
forecasting references are also separate experiments.

```sh
python scripts/run_calendar_price_features.py --prices LOCAL_FROZEN_CSV \
  --reference PRIVATE_COMPLETED_DEC_BASELINE_FULL --out NEW_PRIVATE_OUTPUT \
  --code-commit EXACT_COMMIT
python -m unittest discover -s tests -p test_calendar_price_features.py
```

Private source-preserving namespace bootstrap may bypass unrelated optional
GSFuse package initialization to avoid local iCloud placeholder stalls. Record
that execution detail; do not modify imported estimator or fold code. Keep raw
prices, per-window predictions and serialized weights outside public Git.
