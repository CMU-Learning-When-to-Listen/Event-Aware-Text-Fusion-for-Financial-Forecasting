# CAMEF direction fine-tuning (residual-exclusive, end-to-end) — validation only

Status: completed, exploratory, validation only. Rules: [DIRECTION_FT_PREREG.md](../../docs/experiments/DIRECTION_FT_PREREG.md)
(committed before launch). Metrics: `metrics.json`. Evaluation: `scripts/eval_direction_ft.py`. No test row was used.

## Design (short)

- Cohort `CAMEF-C1DS-NEXTRV-v1`; the model reads one event summary and predicts the residual of the no-text baseline for 16 daily
  targets (2-year yield, 10-year yield, log VIX, market, 12 Ken French industries minus market) at h = 0 and h = 1.
- RoBERTa-large (full fine-tuning) and Qwen2.5-7B (LoRA r = 16). Learning rate chosen on a date-blocked hold-out inside the
  training period; early stopping on hold-out gain, epoch 0 (= no text) if no epoch has a positive hold-out gain.
- Control `shuf`: text permuted within event type among training events, validation text real. 10 seeds per arm for RoBERTa,
  5 for Qwen. Validation 2017-10-11 to 2021-01-05 (811 sessions); window A to 2019-12-31, window B 2020 onward.

## Primary results (97.5% block-bootstrap intervals, h = 0, mean of four aggregate targets)

| Quantity | Gain vs baseline (% of MSE) | Interval (absolute) |
|---|---|---|
| P1 RoBERTa real ensemble, all | +0.82% | [+0.0017, +0.0135] |
| P1 real minus shuf, all | +0.0077 | [+0.0016, +0.0135] |
| P1 window A (to 2019) | +1.45% | [+0.0034, +0.0173] |
| P1 window B (2020) | +0.10% (shuf +0.02%) | [-0.0098, +0.0119] |
| RoBERTa shuf ensemble, all | +0.00% | [-0.0004, +0.0005] |
| P2 Qwen real ensemble | +0.00% | degenerate (see below) |

- **P1 satisfies the three pre-specified conditions** (interval above zero, real minus shuf above zero, window-B point estimate
  above zero and above shuf). The window-B interval includes zero and the point estimate is 0.10%, so the 2020 support is thin.
  The effect is small and sits almost entirely in 2017-2019 (yearly gains 2017 +1.7%, 2018 +2.2%, 2019 +0.6%, 2020 +0.1%).
- **P2 fails and is not informative.** All three Qwen learning rates had zero hold-out gain at every evaluation, so every Qwen
  run kept epoch 0 and its predictions equal the baseline. This says the LoRA reader did not find a hold-out-positive text signal
  under this recipe; it is not evidence about what a better-tuned Qwen reader could do.

## Descriptive results

- RoBERTa real, h = 0 industries (CS0): +0.26% [+0.0007, +0.0083]; real minus shuf +0.0038 [+0.0003, +0.0081].
- RoBERTa real, h = 1 aggregate: +4.23% [+0.0264, +0.0551]; window A +6.07%, window B +2.15% [+0.0066, +0.0572]; real minus shuf
  +0.0401. h = 1 industries: +1.02% (B +0.55%). Every one of the 10 seeds gains on h = 1 (0.032 to 0.053).
- The h = 1 aggregate gain is dominated by log VIX and market return, not yields.
- The h = 1 gain is not a weekend/holiday artefact: 81% of it comes from sessions followed by an ordinary one-day gap, and from
  sessions with no weekend- or holiday-dated event.
- Hold-out-selected learning rate for RoBERTa: 1e-5 (hold-out gain 0.0066; 2e-5 0.0063; 4e-5 0.0005).

## Limitations and confounds (read before using the positive)

1. **Dates and numbers are visible to the model.** The event summaries contain report dates, "week ending" dates and numeric
   levels. The shuf control breaks the text-to-session pairing, so it also removes any calendar or regime information the text
   carries (for example day of month, month of year, 2020 claims levels). A real-over-shuf gain therefore does not show that the
   model reads news direction. The zero-shot labels were checked with date/number masking (scores correlate 0.95-0.98), the
   fine-tuned reader was not.
2. **The control is a no-training arm.** Early stopping returned epoch 0 for 9 of 10 shuf seeds, so shuf is essentially the
   baseline. It is not a model trained with the same capacity on broken pairs that happened to fit hold-out noise equally well.
   A matched-epoch control (shuf trained for the real run's best step) was not run.
3. **h = 1 exceeds h = 0, and no mechanism is established.** For news released on the event date a larger next-session than
   same-session gain is unexpected. Possible causes are event-date alignment in CAMEF, calendar information in the text
   (point 1), or lookahead in the LLM-written summaries or in the pretrained encoder. None was tested. This pattern appeared
   already in the zero-shot labels, and the placebo horizons were zero there.
4. Window B is a post hoc split; the h = 0 effect there is indistinguishable from zero.
5. Validation window is the only held-out period; the registered CAMEF test events were never opened. Validation was reused
   across several analyses in this project, so nominal intervals understate selection effects.
6. Qwen summaries may overlap pretraining; no point-in-time model was available.

## Conclusion

Under the pre-registered rules, the RoBERTa reader (P1) gives a small same-session gain over the baseline and over the
pair-broken control, concentrated in 2017-2019 and not resolved in 2020. The larger next-session gain is consistent across
seeds. Neither result is attributed to news direction yet: date/number leakage and the no-training control are unresolved. The
pre-specified next test is a confirmation with masked dates and numbers and a matched-epoch shuf control; until then the
result is a lead.
