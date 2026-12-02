# Zero-shot LLM direction labels on Fed documents vs the 30-minute return (null)

Owner: Zhaohan Liu. Exploratory, descriptive, validation only, December 2. Script `scripts/eval_fed_direction.py`; metrics
`metrics.json`. Pre-specified in `docs/experiments/DIRECTION_FT_PREREG.md` (Fed check) before the run.

Documents: `FED-PXTX-ALL-REL5-v2` train (171) and validation (149); the reserved `test.jsonl` was never opened. Labels: the same
zero-shot Qwen2.5-7B base direction scores as `results/camef-direction-crosssection-v1` (equity, yields, VIX, surprise;
plain prompt, first 350 words), asked about "a summary of a US economic event or data release". Target: signed 30-minute
S&P 500 return (`ret30`, bp), standardised and winsorised at +-5. Baseline: ridge on event type and four pre-release price
context columns.

| quantity | validation (149) | train (171) |
|---|---:|---:|
| rank correlation, equity score vs ret30 | +0.04 | -0.02 |
| rank correlation, yield score vs ret30 | -0.01 | +0.02 |
| rank correlation, VIX score vs ret30 | +0.03 | -0.01 |
| text-arm gain over baseline (standardised MSE) | -0.12%, 95% [-0.0040, +0.0017] | |

Ridge selected the largest penalty for both the baseline and the text arm. No relation is detectable.

Reading: on the one window of this project with a clean intraday outcome, the zero-shot direction labels show nothing. Caveats:
the prompt was written for data-release summaries and is applied unchanged to FOMC statements, speeches and minutes; the
labeler sees no price context; 149 documents give little power; the signed 30-minute return after a statement is mostly the
policy surprise, which the text cannot contain (`results/fomc-surprise-text-v1`). The CAMEF same-session signal is therefore not
confirmed on Fed documents; it was a signal about scheduled data-release summaries on daily moves, if it is a signal at all.
