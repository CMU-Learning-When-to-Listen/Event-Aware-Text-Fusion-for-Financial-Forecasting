# CAMEF direction fine-tuning: masked-text confirmation with matched controls — validation only

Status: completed, exploratory, validation only. Rules: [DIRECTION_FT_CONFIRM_PREREG.md](../../docs/experiments/DIRECTION_FT_CONFIRM_PREREG.md)
(committed before launch, one amendment before any validation number was read). Metrics: `metrics.json`. Evaluation:
`scripts/eval_direction_ft_confirm.py`. First study: [camef-direction-ft-v1](../camef-direction-ft-v1/summary.md). No test row used.

## Design

RoBERTa-large, lr 1e-5, 5 seeds per arm, same targets, baseline and validation window (2017-10-11 to 2021-01-05, 811 sessions) as
the first study. Dates and numbers are removed from every event summary (training and validation) in the masked arms.
- `mreal`: masked, real pairing, hold-out early stopping.
- `mshuf`: masked, pairing broken within event type, trained, scored at fixed step 978 (control).
- `ushuf`: unmasked, pairing broken, scored at step 978 (control for the first study's real arm).

## Primary results (97.5% block-bootstrap intervals, mean of four aggregate targets)

| Test | `mreal` gain (% of baseline MSE) | Interval | `mreal` minus `mshuf` (step 978) | Window B (2020): `mreal` vs `mshuf` |
|---|---|---|---|---|
| P3 same session (h = 0) | +0.49% | [+0.0003, +0.0088] | +0.0054 [+0.0014, +0.0101] | +0.04% vs -0.17% |
| P4 next session (h = 1) | +2.49% | [+0.0155, +0.0326] | +0.0230 [+0.0152, +0.0320] | +1.16% [+0.0035, +0.0312] vs +0.18% |

By the pre-registered rule both P3 and P4 pass. P3 is marginal (lower bound of the interval 0.0003, 2020 point estimate 0.04%,
interval includes zero). P4 is clear in both windows.

## Descriptive results

- Controls: `mshuf` and `ushuf` at step 978 are indistinguishable from zero for every target group (h = 0 aggregate -0.08% and
  -0.10%; h = 1 aggregate +0.04% and +0.06%). Trained on broken pairs, the reader learns nothing that transfers. The first
  study's real arm beats its matched control `ushuf` on h = 0 (+0.0086 [+0.0026, +0.0150]) and h = 1 (+0.0391 [+0.0261, +0.0545]).
- Masking removes part of the gain. With the same five seeds (0-4): h = 0 aggregate unmasked +0.90% vs masked +0.49%; h = 1
  aggregate unmasked +4.09% vs masked +2.49%. About 40% of the gain depends on dates and numbers; about 60% remains without them.
- Seed variation is larger in the masked arm (one of five seeds is slightly negative at h = 0 and h = 1).
- Industries (12 relative returns): h = 0 +0.16% (interval touches zero); h = 1 +0.53% [+0.0049, +0.0116], window B +0.23%.
- Using the last step instead of hold-out early stopping gives larger gains (h = 1 aggregate +3.62% for `mreal`) with a control
  that is at or below zero; the hold-out stopping rule is therefore not what produces the effect.

## Limits

1. Masking removes dates and numbers, not topic words (for example "pandemic", names of programmes), so regime information
   expressed in words is still available. In 2020 this could carry a time effect.
2. A next-session gain larger than the same-session gain is unexplained. It could reflect event-date alignment in CAMEF, delayed
   reactions, or lookahead in the LLM-written summaries or the pretrained encoder. None was tested here. A placebo-horizon check
   (leads and later lags) exists only for the zero-shot labels, not for the fine-tuned reader.
3. The 2020 window is a post hoc split; the same-session effect there is indistinguishable from zero in every arm.
4. One validation window reused across analyses; intervals are conditional on the chosen candidates.
5. Seeds are 5 per arm, ensemble effects differ from the first study's 10-seed ensemble.

## Conclusion

The fine-tuned RoBERTa reader keeps a small, seed-consistent next-session effect (+2.5%) and a marginal same-session effect
(+0.5%) after dates and numbers are removed, and its matched pair-broken controls are at zero. Dates and numbers account for
about 40% of the unmasked gain. The remaining effect is not explained by the calendar information that was masked, but it is not
attributed to news direction yet: topic-word regime information, event-date alignment and lookahead remain open. The effect is
small and sits mainly in 2017-2019. It is a lead for a test on an independent window, not a finding.
