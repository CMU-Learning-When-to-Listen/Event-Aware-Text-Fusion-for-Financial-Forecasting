# Daily news counts and stance, trailing windows, 1/5/22-session volatility (CAMEF, exploratory, negative)

Motivation (abstract-level reading only): Bodilsen (2025, J. Applied Econometrics) reports that macro-news sentiment improves
long-horizon realized-volatility forecasts and news counts help one-period forecasts. Earlier CAMEF tests here used
event-level text against next- and same-session volatility only; multi-day horizons were untested.

Cohort `CAMEF-C1DS-NEXTRV-v1` (exploratory, not team-certified): train events up to 2017-10-04, validation events
2017-10-11 to 2021-01-05 (chronological); test events never opened, no price after the last validation event date used.
Panel of all sessions (SP500 5-minute bars, RV as in `build_camef_daily_vol_targets.py`), target `y_h(t)` = log mean RV over
sessions t+1..t+h, h = 1, 5, 22; train sessions 2,394-2,415, validation 786-807. Base = HAR (log RV_t, 5- and 22-session mean).
Text sets (fixed in advance, nothing chosen on validation): `counts` (log 1+ events over trailing 1/5/22 sessions), `stance`
(trailing mean of tone, |tone|, neutral share, novelty from the FOMC-trained RoBERTa stance extractor and embedding novelty;
all 8,462 train/validation events incl. weekend dates, summaries cut at 800 words), `both`. Ridge penalty by purged contiguous
5-fold CV on train; validation scored once; block bootstrap with blocks of max(20, 2h) sessions; control = training feature
rows circularly shifted (100 draws), scored on real validation features. Pre-specified primary tests: `both` at h = 5 and 22.
Scripts: `build_camef_event_stance.py`, `run_camef_multiday_vol.py`; metrics `metrics_v1_joint.json`,
`metrics_v2_residual.json`.

Two designs. **v1** (pre-specified): one ridge on [HAR, text] (the penalty also shrinks the HAR terms). **v2** (added after seeing
the v1 validation numbers, so not pre-specified): HAR by OLS, text ridge fitted only to the HAR residual (as in the residual
reader). v2 was added because the v1 `both` arm lost 22-25% of the base MSE, which looked like a design flaw.

## Result (validation gain in MSE over HAR as % of the HAR validation MSE; block interval)

HAR validation MSE: h=1 0.112, h=5 0.106, h=22 0.172 (R2 vs train mean 0.73 / 0.69 / 0.38).

| h | set | v1 gain | v1 interval | v1 shifted-text control mean | v2 gain | v2 interval |
|---:|---|---:|---|---:|---:|---|
| 1 | counts | -0.2% | [-0.0010, +0.0007] | -0.0000 | -0.0% | [-0.0002, +0.0002] |
| 1 | stance | -2.1% | [-0.0070, +0.0019] | -0.0022 | -0.6% | [-0.0037, +0.0022] |
| 1 | both | -16.2% | [-0.0287, -0.0085] | -0.0039 | -2.0% | [-0.0063, +0.0015] |
| 5 | counts | +0.9% | [-0.0012, +0.0031] | +0.0001 | -0.0% | [-0.0005, +0.0005] |
| 5 | stance | +0.4% | [-0.0053, +0.0053] | -0.0052 | -0.7% | [-0.0046, +0.0024] |
| **5** | **both (primary)** | **-24.6%** | [-0.0470, -0.0057] | -0.0092 | -9.3% | [-0.0226, +0.0031] |
| 22 | counts | +4.6% | [+0.0012, +0.0152] | +0.0016 | -0.5% | [-0.0061, +0.0040] |
| 22 | stance | +1.9% | [-0.0128, +0.0165] | -0.0142 | -1.5% | [-0.0144, +0.0065] |
| **22** | **both (primary)** | **-22.1%** | [-0.1066, +0.0399] | -0.0262 | -11.4% | [-0.0596, +0.0298] |

## Reading

- Both pre-specified primary tests are negative: with `both` the text features make the forecast worse than HAR at h = 5 and
  h = 22 in v1 (h = 5 interval entirely below zero), and in v2 the intervals include zero with a negative point estimate. No
  text effect is claimed.
- One v1 entry looks positive: `counts` at h = 22 (+4.6%, interval above zero, above the control's 95th percentile +0.0059). It is
  an ablation, one of nine tests, and it **vanishes in v2** (-0.5%) when the HAR terms are not refitted, so it came from the
  joint ridge re-adjusting the HAR coefficients rather than from additional information in the counts; it is positive both before
  and after 2020-02 (post-hoc split in the json). Event counts also reflect how many documents the collection holds per period
  (99 events in 2008, about 1,200 a year in 2011-2013), so a counts effect could be a coverage artefact, and counts are
  calendar information, not text content. Treat it as a lead at most, to be looked at only on a cohort with stable coverage.
- The stance descriptors (tone, |tone|, neutral share, novelty) add nothing at any horizon in either design.
- The literature result (macro-news sentiment helps long horizons) is not reproduced here. This is not a refutation: different
  news source (CAMEF summaries, LLM-written), different sentiment measure, a 2008-2017 / 2017-2021 split that contains the
  2020 regime, and about 800 validation sessions with 22-session overlapping targets (few independent observations).
- Limits: stance extractor trained on FOMC sentences only, label order assumed; summaries cut at 800 words; events carry dates,
  not times; the v2 design was chosen after seeing v1; post-hoc diagnostics are in the json and were not used for any choice.
