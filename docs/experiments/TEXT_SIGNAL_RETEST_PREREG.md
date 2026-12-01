# Text-signal re-test: protocol fixed before the new data is read

Status: **draft, not frozen**. Owner: Zhaohan. Freeze it (commit hash in the result note) before the first look at the new
data's validation scores. IDs below marked `TBD` must be added to `docs/NAMING.md` in the same PR that first uses them.

## Why this exists

Earlier text tests were null (`results/fed-text-vol-transfer-v1`, `results/fed-text-residual-reader-v1`,
`results/camef-text-nextrv-v1`, `results/camef-residual-reader-v1`, `results/fed-yield-stance-probe-v1`). Two near-zero
leads are labelled *pending re-test on new data* in their result notes. This file fixes how the new data is tested so that
the answer does not depend on choices made after seeing it.

## What the new data must have (check before running anything)

| Requirement | Why | Record in the result note |
|---|---|---|
| Release time per event, and a text cutoff before the price window | text must precede the price move it is tested against | source, precision, how verified |
| The text as released (not a later summary) | later wording may carry later knowledge | source and hash |
| An expectation for the same quantity (futures-implied rate, consensus forecast) | the signal that moves prices is the surprise | source, release time of the expectation |
| Train and validation split by date, no shared price bars | no leakage | split rule and hashes |
| Independent events counted by date | events on one date are not independent | number of dates per split |

If a row is missing, record it as a limit; do not silently drop it.

## Target

`surprise = actual - expected`, scaled by a price-only volatility forecast known before the event, so that heavy-tailed
days do not dominate. Cohort ID: `TBD`. If expectations are not available, the test falls back to the volatility
surprise (log realized volatility minus a price-only forecast) and the result note says the main hypothesis was not tested.

## Tests (these two only; everything else is an ablation)

1. **Primary A, ridge design** (`scripts/run_text_ridge_kit.py`): `base` = event-type dummies + price-context terms; add PCA
   (k in 8/32/128, fitted on train) of frozen RoBERTa-large and frozen Qwen2.5-7B document embeddings
   (`scripts/embed_camef_events.py` form); ridge alpha and k by date-blocked 5-fold CV on train; validation scored once.
2. **Primary B, residual reader** (`scripts/run_fed_text_residual.py --stage a`): arm `A:frozen/res`, width and epochs by
   the same date-blocked CV; 20 seeds; text-permuted control with the same protocol. **Changed from `A:frozen/res+aux`
   (draft, not frozen) on the evidence of `results/camef-planted-signal-v1`**: with a known signal planted in CAMEF, plain
   `res` recovered a 2% signal in 3/3 plantings, `res+aux` in 1/3, `res+aux+align` in 0/3, so the extra losses cost
   sensitivity. The `res+aux` / `res+aux+align` arms (the earlier Fed lead came from `res+aux`) stay as ablations. Planted-signal evidence is
   about sensitivity on CAMEF-sized data only; it says nothing about whether the new data contain signal.

## Decision rule

A text effect is claimed only if, on validation, **both** hold for a primary test: the 10-date block-bootstrap interval
of the squared-error gain over `base` (Primary A: for either encoder, Bonferroni: 95% interval becomes 97.5%) lies above
zero, **and** the text-permuted control does not match it (paired interval above zero). One primary test passing is a
lead, both passing is a finding. Anything else is reported as null with the interval.

No model, hyper-parameter or feature set is chosen on validation. The reserved test split is opened once, only if a
primary test passes on validation, and its result is reported whatever it is.

## How large the data must be (rough guide)

`results/text-signal-power-v1/metrics.json` (simulation, `scripts/text_signal_power.py`; optimistic: independent events,
one clean linear signal, k = 32). Power of the ridge design to put the lower bound above zero, n_train = n_val = n:

| text share of residual variance | n=300 | n=600 | n=1200 | n=2500 | n=5000 |
|---|---:|---:|---:|---:|---:|
| 1% | 0.03 | 0.02 | 0.03 | 0.13 | 0.42 |
| 2% | 0.05 | 0.10 | 0.21 | 0.61 | 0.95 |
| 5% | 0.24 | 0.47 | 0.74 | 0.98 | 1.00 |

Reading: with a few hundred independent events only a text effect explaining 5% or more of the residual can be detected; the
6,160-event CAMEF set (about 2,400 dates) excluded effects of roughly 2% and above but could not exclude 1% or less. State
the number of independent dates and this table in the result note when the new data is smaller than a few thousand events.

## If the result is null

Report it as null, with the intervals, the permuted control and the limits above. Do not add arms after the fact to look
for a positive. A new arm needs a new version of this file.
