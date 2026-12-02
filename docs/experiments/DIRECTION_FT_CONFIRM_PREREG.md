# Direction fine-tuning: confirmation with masked text and matched controls (pre-registration)

Written after seeing the first study's results ([summary](../../results/camef-direction-ft-v1/summary.md)) and before any run of
this one. It is a post hoc follow-up to two named confounds, so it is confirmatory only for those two questions.

## Questions

1. Does the same-session (h = 0) and next-session (h = 1) gain survive when dates and numbers are removed from every event
   summary (training and validation)? Masking rule: month/day/year patterns to `[DATE]`/`[YEAR]`, all other digit runs to `#`
   (identical to the zero-shot labelling mask). Topic words such as "pandemic" remain, so regime information that is expressed in
   words is not removed.
2. Is the pair-broken control a fair comparison? The first study's control mostly stopped at epoch 0 (no training). Here the
   control is trained for the full schedule (6 epochs, lr 1e-5) and scored at its last step regardless of hold-out gain.

## Runs (RoBERTa-large, lr 1e-5 from the first study's hold-out grid; 5 seeds, stopped early only by the time guard)

- `mreal`: masked text, real pairing, hold-out early stopping (same rule as before); last-step predictions also stored.
- `mshuf`: masked text, pairing broken within event type (train + hold-out), last-step predictions = control.
- `ushuf`: unmasked text, pairing broken, last-step predictions = matched control for the first study's real arm.

## Primary tests (Bonferroni 2: 97.5% block-bootstrap intervals, validation 2017-10-11 to 2021-01-05)

- P3: `mreal` ensemble, h = 0, mean of the four aggregate targets, whole window.
- P4: `mreal` ensemble, h = 1, same quantity.

A primary passes if (i) its interval is above zero, (ii) `mreal` minus `mshuf` last-step ensemble (paired by session) has an
interval above zero, and (iii) the window-B (2020 onward) point estimate of `mreal` is above zero and above `mshuf`'s.
Interpretation rules: if P3/P4 pass the gain does not depend on dates or numbers; if they fail while the unmasked result held
against `ushuf`, the first study's gain relied on dates, numbers, or other masked content. Everything else (industries, windows,
per-seed, early-stopped vs last-step, unmasked real vs `ushuf`) is descriptive.

## Not addressed

Lookahead in the LLM-written summaries or in the pretrained encoder, event-date alignment, intraday targets, a point-in-time
model, the reserved test events (never opened).
