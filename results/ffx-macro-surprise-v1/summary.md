# US macro numerical surprise (actual - Forex Factory consensus) vs daily markets, no text (exploratory)

Cohort `FFX-USMACRO-DAILY-v1` (not team-certified). Script `scripts/run_ffx_macro_surprise.py`; design and decision rule are in
its docstring and were fixed before running. Release-day panel 2008-2019: train 2008-2015 (about 917 sessions), validation
2016-2019 (454 sessions) scored once; 2020 onward not read. 2,402 calendar rows, 14 release types; 37 rows moved to the next
session (non-session dates). Calendar: Hugging Face `Ehsanrs2/Forex_Factory_Calendar` (see
`results/forexfactory-calendar-audit-v1`); local date used, release times from official schedules.

Models: M0 price only (previous-session value), M1 = M0 + which release types fall on the day, M2 = M1 + standardised
surprises (signed; absolute for volatility). Primary: M2 vs M1, validation MSE gain, 10-release-day block bootstrap; control:
surprises permuted among training days of the same type (100 draws). M3 (+ text) is not run.

| target | M0 MSE | M1 | M2 | M2 vs M1 gain | 95% interval | Bonferroni (4 tests) interval | permuted control mean / p95 |
|---|---:|---:|---:|---:|---|---|---|
| S&P 500 return (bp) | 6774 | 6753 | 6818 | -65 (-1.0%) | [-312, +155] | [-373, +219] | -65 / +65 |
| volatility surprise (log) | 0.096 | 0.097 | 0.097 | +0.001 (+0.7%) | [-0.001, +0.002] | [-0.001, +0.002] | +0.001 / +0.001 |
| 2-year yield change (bp) | 13.18 | 13.18 | 12.25 | +0.94 (+7.1%) | [-0.07, +2.05] | [-0.34, +2.35] | -0.37 / +0.21 |
| 5-year yield change (bp) | 17.50 | 17.63 | 17.15 | +0.48 (+2.7%) | [-1.04, +2.16] | [-1.45, +2.52] | -0.86 / -0.09 |

## Reading

- The numerical surprise helps the 2- and 5-year yield changes in the direction the literature predicts, and the gain beats
  the permuted control (2-year +0.94 vs control p95 +0.21), but the 95% interval includes zero and the Bonferroni interval
  is wider: **suggestive, not established** with 454 validation sessions.
- No effect on the S&P 500 return or on the volatility surprise.
- Consequence for the text question: text can only be tested as M3 vs M2 on a target where M2 already beats M1. The
  2-year yield is the only candidate, and its M2 gain is not yet reliable. The text arm should wait for more sessions
  (the 2020-2024 data are reserved) and for official release text (BLS/BEA archives).
- Limits: Forex Factory forecasts are a third-party consensus (not Bloomberg/Reuters, not cross-checked against a second
  source); same-day yield changes include other news; the HAR forecast for volatility is fitted on train only.

## Confirmation on 2020-01-01 .. 2024-04-16 (new data; frozen specification, refit on 2008-2019)

Rule fixed before the run: 2-year yield, M2 vs M1, the 95% block-bootstrap interval of the validation MSE gain is above zero
and the gain exceeds the permuted control's 95th percentile. Calendar, S&P 500 5-minute bars (to 2024-04-17) and FRED DGS2/DGS5
(to 2024-04-30). Result: **not confirmed.**

- Frozen specification: M2 breaks down (2-year MSE 442 vs 51). Standardised surprises are unbounded; in March-June 2020
  initial claims were hundreds of training standard deviations from the forecast, so the ridge extrapolates. This is a flaw
  of the specification, not a finding about markets.
- Post-hoc fix (not pre-specified; clip standardised surprises to +-5): 2-year +0.5% [-3.76, +4.35]; 5-year -6.1%; S&P 500
  -2.6%; volatility -1.6%. Also scoring only from 2021-01-01: 2-year +5.4% [-1.01, +8.35], 5-year +2.5% [-5.05, +7.96];
  the 2-year gain exceeds the control p95 (+3.45 vs +1.49), but the interval includes zero.
- Reading: the 2016-2019 lead for yields (+7.1%) has the same sign after 2020 but is small and statistically
  indistinguishable from zero in both periods. Do not cite as established. An M3 (text) arm has no solid M2 to improve on.
- Files: `metrics_confirm_2020-2024_frozen.json`, `metrics_confirm_2020-2024_clip5_from2021.json`. Note: `test_rows_read`
  in these files is hard-coded 0 and refers to the Fed reserved test split, not to the 2020-2024 calendar window.
