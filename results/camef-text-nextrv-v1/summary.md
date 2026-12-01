# CAMEF event summaries -> daily volatility surprise (exploratory, negative)

Exploratory cohort `CAMEF-C1DS-NEXTRV-v1` (not a team-certified cohort): train and validation events of
`splits/manifests/purged_split_c1_date_screen_v1.json` (6,160 train events on 2,405 dates; 2,302 validation events on
974 dates; 7 events from early 2008 lack 22 prior sessions). Test events were never opened. Prices: `SP500.csv`
5-minute Close bars (2008 on), 4,066 sessions.

## Targets (price only)

- Daily realized volatility `RV_d` = sqrt(sum of squared 5-minute Close log returns in session d, bp).
- `HAR` reference: ridge of log `RV_{t+1}` on log `RV_t`, log mean `RV` over 5 and 22 sessions, fitted on all sessions
  up to the last training date (in-sample R2 0.77).
- `surprise (next)` = log `RV` of the first session after the event date minus the HAR forecast made at the last
  session on or before the date. The event text has a date but no release time, so this target is after the text.
- `surprise (same)` = the same for the event date's own session, for event dates that are sessions (train 4,913,
  validation 1,865); the forecast uses only information before that session. The text may describe news released
  during the session.

## Method

Text: the first 800 words of each event's `full_summary` (original length kept as a feature; truncation was
needed because the GPU link was slow). Frozen RoBERTa-large (first three 510-token chunks, token mean-pool) and
frozen Qwen2.5-7B (first 1,024 tokens, mean-pool), A100, 13 minutes (`scripts/embed_camef_events.py`).
Reference `base`: event-type dummies + the three price-context terms. Added: `surface` (log words), PCA of the
embeddings (k in 8/32/128, fitted on train). Ridge alpha and k by date-blocked 5-fold CV on train; validation scored
once; weights 1/events on the same date; 10-date block bootstrap of the squared-error gain over `base`; control:
embeddings permuted within event type among train rows (100 draws).
Scripts: `build_camef_daily_vol_targets.py`, `pack_camef_summaries.py`, `embed_camef_events.py`, `run_camef_text_vol.py`.

## Result (validation; gain > 0 = lower squared error than `base`)

| target | base val MSE (R2 vs train mean) | features | gain | 10-date interval | shuffled-text gain (mean, 5-95%) |
|---|---|---|---:|---|---|
| next session | 0.1191 (+0.003) | surface | -0.0000 | [-0.0000, 0.0000] | - |
| next session | | RoBERTa-large, k=128 | -0.0001 | [-0.0028, +0.0026] | -0.0016 [-0.0033, -0.0001] |
| next session | | Qwen2.5-7B, k=128 | -0.0021 | [-0.0056, +0.0013] | -0.0018 [-0.0041, -0.0005] |
| same session | 0.1099 (-0.001) | surface | -0.0000 | [-0.0000, 0.0000] | - |
| same session | | RoBERTa-large, k=32 | +0.0001 | [-0.0001, +0.0004] | -0.0001 [-0.0002, +0.0001] |
| same session | | Qwen2.5-7B, k=128 | +0.0002 | [-0.0003, +0.0006] | -0.0001 [-0.0005, +0.0002] |

## Reading

- With 36 times the Fed text sample, frozen RoBERTa-large and Qwen2.5-7B document embeddings add nothing
  detectable to the volatility surprise: all intervals include zero.
- The price-only HAR reference already leaves almost nothing to explain: event type and context give validation R2
  of about zero on the surprise. Cross-validation chose the largest ridge penalty, which shrinks every text
  coefficient to about zero.
- Limits: frozen embeddings and a linear readout only (no LoRA, no residual reader here); only the first 800 words;
  summaries are LLM-generated, not the original releases, and their wording may carry later knowledge; events carry
  only a date, so the target cannot start at the release; one `HAR` form; one price series (SP500).
- This does not show that text cannot help; it shows no gain under these settings on this larger set.

## Addendum: signed returns (same cohort, same protocol)

Targets: close-to-close return (bp) of the next session (`zret_next`) or of the event date's own session (`zret_same`,
event dates that are sessions), each divided by the HAR volatility forecast so heavy-tailed days do not dominate.
`base` = event-type dummies + the same price-context terms. Validation, gain = squared-error reduction over `base`.

| target | base val MSE | base direction accuracy | features | gain | 10-date interval | direction accuracy | shuffled-text gain (mean, 5-95%) |
|---|---:|---:|---|---:|---|---:|---|
| next session | 2.461 | 0.559 | RoBERTa-large | +0.0093 | [-0.0488, +0.0651] | 0.544 | -0.0677 [-0.1192, -0.0280] |
| next session | | | Qwen2.5-7B | -0.0340 | [-0.0986, +0.0253] | 0.554 | -0.0716 [-0.1589, -0.0242] |
| same session | 2.218 | 0.564 | RoBERTa-large | -0.0013 | [-0.0095, +0.0071] | 0.532 | -0.0010 [-0.0035, +0.0022] |
| same session | | | Qwen2.5-7B | +0.0088 | [-0.0009, +0.0179] | 0.569 | -0.0018 [-0.0074, +0.0055] |

No text feature set beats `base` with an interval above zero. Direction accuracy of `base` (about 0.56) mostly reflects
the upward drift of the series; text-based accuracy is 0.53-0.57, i.e. not distinguishable from it. The residual reader
was not run on signed returns. Same limits as above (frozen embeddings and a linear readout, first 800 words,
LLM-written summaries, date-only events).

## Lead to re-test on new data (not a finding)

The only result close to zero in the signed-return addendum is Qwen2.5-7B on the event date's own session
(gain +0.0088, interval [-0.0009, +0.0179]; direction accuracy 0.569 against 0.564 for `base`). The interval includes
zero, the accuracy difference is 0.005, it is one of eight comparisons in the addendum with no multiplicity
correction, and the same features give no gain on the volatility surprise. **Status: pending re-test on new data.**
Not to be cited as evidence that text helps.

Re-test rule (fixed now): the same Qwen2.5-7B PCA(128) + ridge design with alpha chosen by date-blocked CV on the
new training rows; events from a later period or another source not used here (the test events of the manifest stay
reserved for the team's own protocol); a text effect counts only if the 10-date interval of the gain over `base` is
above zero and the text-permuted control is not better.
