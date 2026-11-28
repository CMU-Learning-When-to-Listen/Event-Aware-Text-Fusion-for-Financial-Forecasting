# C05: separate conditional-risk quantile diagnostic

Owner Nicole. Status: implementation prepared for review; **no real-market
fit or score has been run**. Runner `scripts/run_calendar_risk_quantiles.py`.
This is a separate risk/distribution question. A lower quantile loss does not
answer whether text improves signed-return MAE, establish mean-return alpha,
or establish trading profit. The original signed-MAE endpoint remains primary
for its own research question.

Question: can35 past OHLC bars and calendar/gap features forecast the
conditional return distribution more usefully than fixed unconditional
quantiles? Compare two fixed price-conditioned references with one
unconditional reference. No candidate, hyperparameter, quantile or evaluation
metric is chosen after inspecting select/score.

## Same population and observed inputs

Reuse `SPX-PX6-CAL-GRID5-DEC-v1`, the strict calendar loader and the C02
`calendar-price-features-v1` API with exactly167 observed-only features:
140 flattened OHLC values and27 derived calendar/return/range/RMS/gap
features. Require the C02 reference config/audit, source hash, feature names,
clock, price hash, exact counts and all fold anchor/target hashes to match.
The new runner adds no time period, instrument or price bar. Use existing
fit144,244 windows (2,014 dates, through2015), select36,032 (503 dates,
2016–2017), score24,855 (348 dates,2018–2019-05-22) with full-support purging
and zero shared bars. No original-validation or market-test values/labels are
constructed. All periods and the score have already been used in project
development: this is exploratory, not an independent confirmation.

## Fixed candidates

1. `TrainQuantiles`: fit-only empirical quantiles0.1/0.5/0.9 of each of six
   signed cumulative-return horizons; `numpy.quantile(method="linear")`.
   Forecasts are constant across evaluation examples.
2. `PastRMSQuantiles`: reuse C02's
   `intraday_close_rms_last34_intervals_bp` from the35 observed Close bars.
   Only adjacent observed pairs with actual UTC separation exactly5minutes
   contribute; overnight changes are excluded. Set one floor from fit only:
   the10th percentile of strictly positive fit RMS values, minimum1e-6bp.
   If all fit RMS values are zero, use a fixed1bp floor. At horizon h,
   `scale=max(past_rms,fit_floor)*sqrt(h/5)`. Fit0.1/0.5/0.9 quantiles of
   `signed_return_h/scale_h`, then multiply by each receiving example's scale.
   There is no evaluation calibration or fitted mean. The calibrated median
   can be nonzero. The sqrt(h/5) factor is a declared normalization and
   cancels within each per-horizon calibration; no diffusion law is inferred.
3. `none+GBDT~none~none`, forecast variant `gbdt_quantiles`: eighteen
   independent HistGradientBoostingRegressors, one for each of three quantiles
   and six horizons. `loss="quantile"`, quantile0.1/0.5/0.9,100iterations,
   15leaves,minimum50rows/leaf,L2=1,learning_rate0.1,early_stopping=False.
   Retain and record library defaults/version; use four CPU threads.
   C02's StandardScaler is recomputed on fit only and reused for select/score;
   no target scaling. No hyperparameter/iteration/checkpoint selection occurs.

`TrainQuantiles`/`PastRMSQuantiles` are proposed reference IDs for addition
to NAMING in the reviewed change. Neither denotes a trained deep network.
Fixed100tree iterations are a bounded recipe, not proof of convergence.

## Metrics and crossing policy fixed before execution

Primary metric is **raw mean pinball loss in bp**, equal weight across windows,
the six horizons and the three fixed quantiles. For error e=y−qhat and
quantile tau, loss=max(tau*e,(tau−1)*e). Report per-quantile and per-horizon
loss as well. Use the same metric for all three candidates.

Independent quantile trees can cross. Report raw adjacent-quantile crossing
rate and raw lower/upper endpoint crossing rate across window×horizon pairs.
Always apply a predeclared per-example/per-horizon ascending sort of all
three quantile predictions for an operational noncrossing interval. Report
**both raw and sorted pinball loss**; sorting is never selected from score.
Empirical and positive-scale empirical baselines should already be ordered.

Secondary metrics for the sorted80% central interval are empirical coverage,
mean width in bp and proper interval score:
`(upper−lower)+10*max(lower−y,0)+10*max(y−upper,0)`.
Report horizon-specific values. Also report these metrics on raw endpoints
if every lower endpoint is <= its corresponding upper; if any raw endpoint
is inverted, raw interval metrics are explicitly undefined/null rather than
using negative widths or dropping offending rows. Sorted interval metrics
remain defined. Marginal empirical coverage is not a conditional or
finite-sample coverage guarantee, and interval width alone is not success.

Fit, select and score metrics are reported separately. All estimators and
fit-only calibrations are frozen before any score prediction. Record a
`score-started.json` marker before the single score pass. Refuse an existing
output directory; no automatic resume/refit or repeated score pass. At later
analysis use paired5/10-date-block comparisons of saved per-window pinball
loss (2,000 circular block resamples, equal window weight); these are
exploratory intervals conditional on the fixed candidates and do not adjust
for all previous project choices. Do not promote a quantile winner as a
signed-return MAE improvement.

## Execution and artifacts

```sh
python scripts/run_calendar_risk_quantiles.py --prices "$FROZEN_PRICES" \
  --reference "$COMPLETED_C02_FULL" --out "$NEW_PRIVATE_OUTPUT" \
  --code-commit "$EXACT_COMMIT"
```

`--audit-only` constructs permitted development folds and validates reference
metadata/features, writes config/audit, then exits before any fitting. Audit
and full execution require distinct new output directories. The runner never
submits a job. Full fitting requires root review of this declared protocol.

Private weights include the fit-only scaler, empirical quantiles, RMS floor
and standardized quantiles, plus18trees. Private per-window raw quantiles,
truth and anchor times are saved for each fold; sorted forecasts are a
deterministic transform. Publish only aggregate config/metrics/provenance,
paired uncertainty and figures. Keep raw prices/forecasts/weights private.
Checksums and resolved estimator parameters make execution reviewable.
