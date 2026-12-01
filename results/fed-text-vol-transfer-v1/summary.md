# Fed text -> post-release volatility surprise (negative result)

Cohort `FED-PXTX-ALL-REL5-v2`: 171 train (two incomplete statements excluded) and 149 validation releases.
Input `train.jsonl` / `val.jsonl` checked against the recorded `jsonl_sha256` (both match, locally and on the
GPU box). Text field: `model_text`. `test.jsonl` was never opened. Validation scored once; no model chosen on it.

## Question

Does a stance extractor trained on public FOMC sentences (no price labels) predict the post-release
volatility *surprise* better than event type alone?

Target: `premium_h = log RV_h - log(ordinary-day model forecast)`, h = 20 and 30 minutes (the no-text
baseline of `fed-spx-post-release-vol-v1`). Also `log(|return_30| + 0.5)`.

## Method

- Extractor: RoBERTa-large fine-tuned on FOMC stance sentences (official train split, 10% dev for epoch
  selection, seeds 0-2, dev macro-F1 0.701 / 0.745 / 0.748). Run: `scripts/score_fed_text_stance.py`
  (A100, 353 s). Each release is split into sentences (29,001 in total) and scored; document features are
  averaged over the three seeds.
- Feature sets added to event-type dummies: `surface` (log words, log sentences, TF-IDF novelty vs the
  previous release of the same type), `stance` (net hawk-dove, neutral share, extremes, change vs previous
  same-type release, stance x novelty), `frozen_emb` / `tuned_emb` (PCA-8 of document embeddings, fitted on train).
- Ridge, strength chosen by date-blocked 5-fold CV on train; control: stance features permuted among train
  rows of the same type (200 draws). Paired 10-date block bootstrap on weighted squared error.
- Run: `scripts/run_fed_text_vol_transfer.py` (needs `exchange_calendars`, `scikit-learn`).

## Result (validation; gain > 0 means lower squared error than event type alone)

| target | features | MSE gain vs type-only | 10-date interval |
|---|---|---:|---|
| premium20 | surface | -0.032 | [-0.057, -0.009] |
| premium20 | stance | -0.058 | [-0.102, -0.010] |
| premium20 | frozen_emb | +0.007 | [-0.017, +0.035] |
| premium20 | tuned_emb | -0.012 | [-0.043, +0.019] |
| premium20 | stance, shuffled train (mean of 200) | -0.045 | 5-95%: [-0.117, -0.017] |
| premium30 | surface | -0.044 | [-0.066, -0.023] |
| premium30 | stance | -0.023 | [-0.063, +0.017] |
| premium30 | frozen_emb | -0.080 | [-0.137, -0.025] |
| premium30 | tuned_emb | -0.068 | [-0.128, -0.011] |
| premium30 | stance, shuffled train (mean of 200) | -0.026 | 5-95%: [-0.114, +0.002] |
| abs30 | stance | -0.043 | [-0.230, +0.133] |
| abs30 | tuned_emb | +0.047 | [-0.033, +0.125] |

Event type alone already explains much of the surprise (validation R2 vs train mean: 0.49 for premium20,
0.43 for premium30), consistent with the earlier volatility experiment. No text feature set beats it with an
interval above zero. The real stance features are indistinguishable from permuted ones.

## Reading

- With this cohort and extractor, text content adds nothing detectable to the volatility surprise beyond
  event type. This is a negative finding, not evidence that text can never help.
- Limitations: the stance extractor was trained on FOMC statement-like sentences and is applied to
  speeches (76 of 149 validation releases, only 46 of 171 training releases), so the training and
  validation mixes differ; sentence-label order (0 dovish, 1 hawkish, 2 neutral) is assumed, which does not
  affect the volatility targets; 171 training rows limit any text model; FOMC statements alone (89 train,
  18 validation) are too few for a separate fit.
- Not run: price-model text-collapse diagnostics (effective rank, gradient ratio), a signed-return target,
  and a LoRA-tuned LLM extractor on this cohort.
