# Post-release move size is predictable from pre-release volatility, not from the clock

Owner: Joye (Zhaohan). Exploratory CPU analysis on `FED-PX-REL5-v1`, fit on train (978 rows),
scored on validation (207 rows, 192 instants, 165 dates). No text, no training on GPU, no test
row read. The reference forecasters below are fixed before scoring; nothing was selected on
validation. Comparison is price-only: it does not evaluate any text arm.

**Question.** The signed 20/30-minute return is close to unforecastable (zero return and the CNN
differ by under 0.03 bp MAE). Is the *size* of the move after the decision time forecastable, and
does anything about the release (type, later text) add to ordinary volatility dynamics?

**Target.** `RV(h) = sqrt(sum of squared 5-minute Close log returns in bp)` over the first h = 20
or 30 minutes after the decision Close `C(T0)`. Same decision time, cohort, instant weights and
paired date-block bootstrap (10-date blocks, 2,000 draws, seed 23) as the endpoint task. A
magnitude forecast cannot change the MAE-optimal point forecast of a symmetric signed return,
so this is a risk question beside, not instead of, the signed-return comparison.

**Features (all known by the market time).** Ordinary-day median RV at the same decision clock
(`clock`); log per-bar volatility of the last 34 and 12 input returns and of the previous
20 sessions (`pre`); event-type dummies (`type`). Ridge in log RV, alpha 1 on standardized columns,
predictions `exp(fit)`.

## Validation MAE of RV in bp (lower is better; mean RV 18.85 at 20 min, 23.11 at 30 min)

| Forecast | RV20 MAE | RV30 MAE | RV30 R² (log) |
|---|---:|---:|---:|
| `TrainMedian` | 11.575 | 13.511 | −0.003 |
| `OrdinaryClockMedian` | 11.460 | 13.386 | −0.018 |
| `Ridge[clock]` | 11.471 | 12.990 | +0.083 |
| `Ridge[clock+pre]` | 9.234 | 10.579 | +0.422 |
| `Ridge[clock+pre+type]` | 9.074 | 10.139 | +0.451 |
| `OrdinaryDayRidge[clock+pre]` (fit on 150,311 non-release windows) | **8.672** | **9.443** | +0.462 |
| `OrdinaryDayRidge+TypeOffset` (adds per-type train mean excess) | 8.859 | 9.954 | +0.468 |

R² is log-RV error against the weighted training mean of log RV.

## What the paired intervals say (MAE(A) − MAE(B), 10-date-block 95%; negative favors A)

| Contrast | RV20 | RV30 |
|---|---|---|
| `Ridge[clock+pre]` vs `OrdinaryClockMedian` (gain) | +2.23 [0.49, 4.98] | +2.81 [0.71, 6.14] |
| `+type` over `clock+pre` (gain) | +0.16 [−0.63, 1.10] | +0.44 [−0.38, 1.46] |
| `OrdinaryDayRidge` minus `Ridge[clock+pre]` (events-only fit) | −0.56 [−1.59, 0.20] | −1.14 [−2.34, −0.28] |
| `OrdinaryDayRidge` minus `Ridge[clock+pre+type]` | −0.40 [−1.28, 0.30] | −0.70 [−1.75, 0.13] |
| `OrdinaryDayRidge` minus `+TypeOffset` | −0.19 [−1.23, 1.04] | −0.51 [−1.64, 0.48] |

Five-date-block intervals are in `metrics.json` and agree in sign. Intervals are unadjusted, reuse
validation once, and the contrasts were not corrected for multiplicity.

## Event premium

Mean log ratio of realized RV to the ordinary-day forecast with the same clock and pre-release
state (positive: more volatile than an ordinary window in the same state):

| Type (validation) | Rows | RV30 premium | RV20 premium |
|---|---:|---:|---:|
| All | 207 | +0.128 [0.070, 0.195] | +0.128 [0.053, 0.209] |
| `fomc_statement` | 18 | +0.555 | +0.651 |
| `fomc_minutes` | 17 | +0.396 | +0.509 |
| `fed_board_monetary_release` | 55 | +0.152 [0.027, 0.293] | +0.155 [0.007, 0.319] |
| `fed_speech` | 95 | +0.040 [−0.072, 0.157] | +0.035 [−0.097, 0.167] |
| `fed_testimony` | 21 | −0.002 | −0.118 |

Intervals are shown for groups with enough dates for ten-date blocks; the small groups have point
values only. Training premiums are larger for FOMC statements (log +1.15 at 30 minutes), driven by
the 2008–09 era, which is why the offset reference overshoots on validation.

## Findings and limits

1. Post-release RV is forecastable from pre-release volatility (R² of log RV 0.42–0.46) and not
   from time of day; ordinary volatility clustering explains most of it.
2. Event type adds little beyond that state: point gains of 0.2–0.4 bp whose intervals include
   zero. FOMC statements and minutes show the largest premium but have 18 and 17 validation rows.
3. A model fit on 150,311 ordinary windows predicts release windows at least as well as one fit on
   978 releases, significantly better at 30 minutes. Sample size, not model capacity, limits the
   release-only fit.
4. The largest remaining errors are FOMC statements (per-type MAEs in `metrics.json`): the size of
   the reaction there likely depends on surprise, which neither price nor event type contains.
   This is where any text effect would have to appear, and validation has only 18 such rows.

Limits: one validation period (2019–2021, calmer than training, mean RV 23 vs 25 bp); no text, no
test; the ordinary-day windows come from the same frozen file before the last train release;
overnight-crossing inputs follow the cohort rule and inflate `p35` for early-morning releases.
Validation is reused development evidence, not an independent confirmation, and none of this is a
claim about trading value.

Reproduce: `python scripts/run_fed_spx_post_release_vol.py --prices <frozen SP500.csv>` (needs
`exchange_calendars`; about 10 seconds on CPU). Tests: `tests/test_fed_spx_post_release_vol.py`.
Inputs are checked against the frozen hashes in `provenance.json`.
