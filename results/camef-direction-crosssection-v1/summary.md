# LLM direction scores and an industry cross-section for CAMEF events (first nominal positives; not a confirmed forecast)

Owner: Zhaohan Liu. Exploratory, validation only, December 2. Scripts: `scripts/label_camef_direction.py` (labels, one A100),
`scripts/run_camef_direction_crosssection.py` (design, primaries and decision rule in its docstring, fixed before the first
run). Metrics: `metrics_*.json` in this folder. Cohort `CAMEF-C1DS-NEXTRV-v1` (8,462 event summaries; train events to
2017-10-04, validation events 2017-10-11 to 2021-01-05; test never opened).

## What was added

1. **Direction and strength labels.** Qwen2.5-7B reads only the summary text (first 350 words) and answers four multiple-choice
   questions (effect on US stocks, Treasury yields and VIX, and how surprising the news is). No answer is generated: the
   probabilities of the letters A-E at the answer position are turned into an expected score. Variants: base model with a plain
   prompt (primary), base model with dates and numbers removed from the text (`--mask`), Instruct model with masked text.
   A third Instruct run on unmasked text was still queued when this note was written and is not reported.
2. **Cross-section.** Ken French 12-industry daily portfolios and the daily market factor (Mkt-RF + RF), 2008-2026, from the
   Dartmouth data library; FRED DGS2, DGS10, VIXCLS. Industry targets are the return of each industry minus the market return.
3. **Same-session explanatory control first** (h = 0: the session's own change against the text of that session), then the forecast
   (h = 1: the next session after the events' session). Baseline: lagged changes and levels, day of week and per-category
   event counts; for industries also the lagged market and own relative return. Text arm: ridge on the 7 session-level
   scores (4 scores plus three score x surprise products) fitted to the baseline residual, penalty by purged contiguous-block CV.
   Control: circularly shifted training score rows (100 draws). Interval: 10-block bootstrap, Bonferroni 4 intervals at 98.75%.

Pre-specified primaries: PC (h = 0, aggregate: 2-year yield, 10-year yield, log VIX, market return), CS0 (h = 0, 12 industries),
F1 (h = 1, aggregate), CS1 (h = 1, industries). A primary passes if its 98.75% interval is above zero and the gain exceeds the
control's 95th percentile. The forecast primaries count only if PC passes.

## Results (gain over the no-text baseline, percent of standardised MSE; PASS/fail by the rule above)

Validation sessions 2017-10 to 2019-12 (558 / 557 sessions): the local yield files end 2019-12-31.

| labels | PC | CS0 | F1 | CS1 |
|---|---|---|---|---|
| Qwen2.5-7B base, plain | +3.10% PASS | +0.33% fail | +5.28% PASS | +1.34% PASS |
| Qwen2.5-7B base, dates and numbers masked | +2.95% PASS | +0.44% fail | +5.20% PASS | +1.32% PASS |
| Qwen2.5-7B Instruct, masked | +1.18% fail (lower bound -0.0000) | +0.04% fail | +5.24% PASS | +1.37% PASS |

Per-target gains of PC (base, plain): 2-year yield +4.09% [0.010, 0.043], log VIX +3.16% [0.018, 0.066], market return +3.54%
[0.010, 0.027], 10-year yield +0.74% (interval includes zero). Rank correlations of the scores with the targets on validation
event days (h = 0): yield score vs 2-year change +0.11, volatility score vs log VIX change +0.18, equity score vs market return +0.14.

New-data check: yields extended to 2020-12 (validation sessions to 2021-01-05; 2020 was not scored before this note).

| window | labels | PC | F1 | CS1 |
|---|---|---|---|---|
| 2017-10 to 2021-01 (811 sessions) | base, plain | +0.97% fail | +4.31% PASS | +0.77% PASS |
| 2017-10 to 2021-01 | Instruct, masked | +0.02% fail | +4.03% PASS | +0.62% fail |
| **2020 only (253 sessions)** | base, plain | **-1.46% fail** | +3.17% fail | +0.36% fail |
| **2020 only** | Instruct, masked | **-1.32% fail** | +2.62% fail | +0.11% fail |

## What the diagnostics say (post-hoc; none pre-specified)

- **Horizon profile** (base, masked, placebo horizons included): h = -2 +0.15%, h = -1 -0.03%, h = 0 +2.94%, h = 1 +5.18%,
  h = 2 +0.21%, h = 3 -0.42%, h = 5 +0.01%. The signal sits in a sharp two-session window after the event and is zero before and
  after. That is the signature of an event reaction, not of slow-moving predictability.
- **Why the next session is stronger than the same session.** 26% of CAMEF events are dated on a weekend or holiday and are
  assigned to the previous session, so their reaction lands in the next session. With only session-dated events (base, masked):
  PC +2.18% PASS, F1 +2.08% fail, CS1 +0.77% PASS; with only non-session-dated events: PC +0.95% fail, F1 +2.35% PASS,
  CS1 +0.05% fail. So the "forecast" gain F1 is largely the reaction to events that happen after the previous close, not
  predictability of the day after the reaction. For session-dated events no next-session gain is resolved at the aggregate level.
- **Event-type identity.** Subtracting the training mean score of each event type (type-demeaned scores): PC +2.21% fail
  (lower bound -0.0003), F1 +5.63% PASS, CS1 +1.04% fail. Part of the same-session gain is event-type information.
- **Memory.** Removing dates and numbers changes the scores very little (correlation with the unmasked score 0.95-0.98) and does
  not change any result, so the labels are not driven by dates or data values in the text. This does not exclude that the model
  recognises events from their wording; there is no point-in-time model here, so every positive result is an upper bound for
  use in real time.
- **Labeler agreement.** Base and Instruct scores correlate 0.86 (equity), 0.74 (yields), 0.67 (volatility), 0.74 (surprise).
- **Industries (base, plain, h = 1, descriptive).** Utilities +3.9%, Non-durables +3.5%, Manufacturing +2.9%, Shops -1.8%,
  Money -4.4% (relative to their own baselines). Same-session industry gain is not resolved (CS0 fails).

## Reading

- Unlike the pooled-embedding tests (`results/camef-daily-embedding-panel-v1`), a text-derived signal here beats its baseline
  with an interval above zero, and it does so because of two changes: a readout that can see direction (an LLM score, not a pooled embedding) and a target
  that is the event's own reaction. The size is small: 2-3% of the MSE of daily changes.
- It is **not established**. On the 2020 window (the first data scored after the design was fixed) the same-session test fails for
  both labelers, with a negative point estimate; the extended window fails PC; the Instruct labeler is borderline on PC even
  in 2017-2019; and the forecast and cross-section gains disappear or become unresolved once the event-timing structure is
  accounted for. The 2020 window is short (253 sessions) and extreme, so it is a weak test, not a refutation.
- The cross-section helps a little in the sense that CS1 passes in 2017-2019, but it is not confirmed on 2020 and CS0 (same
  session) fails, so there is no consistent industry-level reaction yet.

## Limits

- One news source with dates only; LLM-written summaries; one family of labeler (Qwen2.5-7B, base and Instruct); no point-in-time
  model; zero-shot prompts fixed before running (no prompt tuning).
- The 2020 window was added after seeing 2017-2019, and the session/non-session, demeaned and horizon-profile analyses are
  post-hoc diagnostics; the primaries are the four listed above.
- Daily targets contain all other news of the day; no intraday data (8:30 releases need pre-market prices).
- Industry targets share one market factor; the 12 industry tests are not independent.
- Test events and the reserved Fed test split were not read.

## Next

1. A confirmation set the design has not seen: Fed releases and the macro text (`results/ffx-macro-text-v1`) scored with the same
   labels, same-session first.
2. Intraday targets around 8:30 and 10:00 releases to remove the same-day noise (needs TAQ ETFs or futures).
3. A point-in-time labeler or a masking scheme that hides the event identity, to bound the memory risk.
4. If the same-session signal holds, then test it as an input to the price model (GS-Fuse), not before.
