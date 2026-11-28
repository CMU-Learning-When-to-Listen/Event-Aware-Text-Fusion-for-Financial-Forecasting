# Conditional risk is more predictable than the signed-return median in this development comparison

Completed, owner Nicole, source `88a12288841d2e8fb1029e848fc75540fc02e881`.
This is C05's separately declared distributional diagnostic on
`SPX-PX6-CAL-GRID5-DEC-v1`. It does not replace the primary signed-return MAE
question. Fixed quantile GBDT improves mean pinball loss over both unconditional
training quantiles and a past-volatility scale reference in the reused2018–May2019
development period. No text is used, and no independent final test was scored.

| Forecast | Mean raw pinball (bp) | Central80% coverage | Mean interval width (bp) |
|---|---:|---:|---:|
| TrainQuantiles | 3.659464 | 84.27% | 37.1948 |
| PastRMSQuantiles | 3.364175 | 80.78% | 33.5400 |
| Quantile GBDT | 3.313953 | 82.25% | 34.4268 |

Pinball averages the .1/.5/.9 quantile losses over six horizons and equal-weight
windows; it is not return MAE. GBDT improves over TrainQuantiles by0.345511bp
(9.44%;10-date-block95%CI[0.272222,0.434149]) and over PastRMSQuantiles by
0.050222bp(1.49%;CI[0.034988,0.067187]). PastRMSQuantiles improves over the
unconditional reference by0.295289bp(CI[0.230144,0.373932]). These intervals
condition on fixed exploratory candidates and do not correct project-wide selection.

Raw adjacent-quantile crossing is0 for all three references, so the predeclared
sorting operation makes no difference in this score. Mean80% interval scores are
57.58497/48.69427/47.24847bp respectively; coverage alone is not an optimization
criterion or a conditional-coverage guarantee. The proper losses and interval
widths must be considered together.

![Fixed quantile reference losses and paired date-block improvements.](risk-comparison.png)

Fit/select/score windows remain144244/36032/24855, with disjoint full price
support. The167 features and strict-calendar cohort exactly match C02. GBDT has
18 independent fixed100-iteration quantile estimators, using the same tree settings;
there is no tuning, checkpoint choice or score-dependent repair. StandardScaler
and empirical quantiles use fit only. PastRMS uses only five-minute pairs among
35 observed closes, a positive-fit-RMS10th-percentile floor, and fit-only
standardized-return quantile calibration. The fixed sqrt(h/5) factor cancels
within per-horizon calibration and is not evidence of a diffusion model.

All private file/source hashes matched. Saved metrics were recomputed from
private forecasts (maximum absolute reduction-order difference1.78e-15;
absolute tolerance1e-12); reload of all fitted weights reproduced forecasts
exactly. Target/anchor parity with the C02 cohort passed. The extra deterministic
prediction replay is verification, not another fit or selection pass. Five
focused tests passed. Private prices, weights and per-window quantiles remain
outside public Git.

[Protocol](../../experiments/calendar-risk-quantiles-v1/README.md),
[metrics](metrics.json) and [provenance](provenance.json) retain all folds,
calibration rules and raw/rearranged results. The evidence supports accessible
conditional-risk information for these fixed references in this development
period. Temporal confirmation and text's incremental distributional value remain
untested; it establishes neither a signed-median forecasting advantage nor profit.
