# End-to-end direction fine-tuning on CAMEF: pre-specification (written before the run, December 2)

Status: planned, one A100, about 8 hours, unattended. Owner: Zhaohan Liu. Exploratory cohort `CAMEF-C1DS-NEXTRV-v1`, no team
certification, no test rows (Fed `test.jsonl` and CAMEF test events are never loaded).

## Question

The zero-shot LLM direction scores (`results/camef-direction-crosssection-v1`) explained 2-3% of the MSE of same-session
market, yield and VIX changes in 2017-2019 but not in 2020, and the zero-shot labeler may carry memory. Does an encoder trained
end to end on the residual of the no-text baseline, with a multi-target and cross-sectional head, find a text signal that
(a) exceeds the pair-broken control and (b) holds on 2020, which the zero-shot labels did not?

## Design (all fixed here)

- Targets: 16 standardised session-level targets at two horizons (h = 0 same session, h = 1 next session): 2-year yield, 10-year
  yield, log VIX, market return, 12 Fama-French industry returns minus the market. Baseline B and definitions as in
  `scripts/build_direction_ft_targets.py` (same panel as the cross-section note; yields to 2020-12).
- Model: encoder, pooled vector, zero-initialised linear head with 32 outputs; loss is the masked squared error on the residual
  R = Y - B only (no auxiliary or alignment loss). Epoch 0 is the no-text baseline. Event inherits its session's residual.
- Selection: last 15% of training sessions as a date-blocked hold-out (5-session purge); keep the checkpoint with the best
  hold-out gain, g = 0 if none is positive. Learning rate chosen on the hold-out gain of the real arm, seed 0, from a fixed 3-point
  grid per backbone. No validation number is used for any choice.
- Arms: `real`; `shuf` (texts permuted among training and hold-out events of the same event type, same selection protocol,
  validation text real).
- Backbones and seeds: RoBERTa-large full fine-tune (10 seeds per arm, 6 epochs, max 384 tokens); Qwen2.5-7B LoRA r = 16 on
  q, v (5 seeds per arm, 3 epochs, max 256 tokens).
- Evaluation (`scripts/eval_direction_ft.py`): session-level g = mean over the session's events of the event prediction (0 if no
  event); forecast = B + g; ensemble = mean g over seeds of an arm; gain = mean over targets of the standardised squared-error
  reduction relative to B; interval = 10-block bootstrap over validation sessions (blocks of 20).
- Validation window: events and sessions 2017-10-11 to 2021-01-05, split post hoc into A (to 2019-12-31, the window the zero-shot
  labels were explored on) and B (2020-01-01 to 2021-01-05, never used for any design choice here).

## Primary tests (Bonferroni 2: intervals at 97.5%)

- P1: RoBERTa real ensemble, h = 0, mean over the four aggregate targets, whole window.
- P2: Qwen real ensemble, same quantity.

A primary passes if (i) its interval is above zero, (ii) real minus shuf ensemble (paired by session) has an interval above zero,
and (iii) the window-B point estimate of the real ensemble is above zero and above the shuf ensemble's. A text effect is claimed
only if a primary passes. Everything else is descriptive: the industry mean (CS0), the h = 1 aggregate and industry means (F1,
CS1), window A and B separately, per-seed gains, hold-out gain traces, single-seed and ensemble comparisons.

## Fed check (cheap, descriptive)

The 320 Fed train and validation documents are scored with the zero-shot labels (base model, plain prompt, first 350 words) and
compared with the signed 30-minute S&P 500 return after the release (validation only, N = 149): rank correlation of the equity
and yield scores with the return and a paired-bootstrap interval, on top of event type. This is a sanity check of the label on a
window the labels never saw, with little power.

## Not in this run

Instruct labels on unmasked text (stopped to free the GPU), intraday targets, a point-in-time labeler, GS-Fuse itself.
