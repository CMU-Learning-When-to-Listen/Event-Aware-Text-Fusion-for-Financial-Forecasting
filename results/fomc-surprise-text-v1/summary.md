# FOMC text vs the market-measured policy surprise (exploratory; nominal primary pass that does not survive a time control)

Script: `scripts/run_fomc_surprise_text.py` (design and decision rule in its docstring, fixed before running). Metrics:
`metrics.json`. Events: the 143 `fomc_statement` / `fomc_minutes` releases of `FED-PXTX-ALL-REL5-v2` train (114) and
validation (29); test never read. Surprise: SF Fed USMPD surprises (Acosta et al. 2025; `monetary-policy-surprises.zip`,
sha256 `ee9f98bc...af0d`, rows after 2021-08-18 dropped on read), 30-minute window -10/+20 minutes, so it is an outcome, used
only as a target (part 1) or an explanatory control (part 2). All 143 events matched by date; USMPD release times equal the
cohort's `market_et` (largest difference 4 minutes). Text: 5 stance descriptors (tone, hawkish-minus-dovish share, neutral
share, and changes of the first two against the previous release of the same type) from the FOMC-sentence RoBERTa-large
classifier, no price label.

## Pre-specified tests (all 143 events, OLS with HC3 Wald tests; claim needs p < 0.025)

| test | result |
|---|---|
| 1a: corr(change in tone, surprise) | r = +0.15, 95% bootstrap [-0.20, +0.45], p = 0.07 |
| 1b: stance block -> surprise, given type | p = 0.72 (R2 0.00 -> 0.12) |
| 2 sanity: surprise (|mps|, mps) -> S&P 500 premium, given type + price context | p = 0.006 (R2 0.13 -> 0.17) |
| **2 primary: stance block -> premium, given type + context + surprise** | **p = 0.007** (R2 0.17 -> 0.25); within-type permutation p = 0.014 |

Out-of-sample secondary (train fit, validation 29 events once): no interval above zero. Text -> surprise: stance +1.3% of
base MSE, embedding PCA-16 +4.8% (prediction-actual correlation 0.68, interval [-0.03, +0.77]). Text -> premium: surprise
+2.9%, surprise+stance +5.9%, stance +5.0%, all intervals including zero, and not above the permuted control's 95th percentile.

## Post-hoc robustness of part 2 (run after seeing the primary; not pre-specified)

| variant | p of the stance block |
|---|---:|
| primary as specified | 0.007 |
| + log document length | 0.0003 |
| **+ linear time trend** | **0.43** |
| **+ era dummies (2012, 2016, 2020)** | **0.17** |
| + log length + era dummies | 0.04 |
| neutral share alone / + length + era | 0.0008 / 0.057 |
| statements only (105) / minutes only (38) | 0.066 / 0.17 |
| train rows only (114) / validation rows only (29) | 0.021 / 0.23 |
| drop the 5 largest residuals | 0.002 |

The effect comes almost entirely from the neutral share (coefficient -1.26, se 0.38: more neutral language goes with a
lower post-release volatility premium). The neutral share correlates 0.69 with the calendar year and 0.66 with document
length, and a linear time trend or era dummies remove most of the effect.

## Reading

- Text does not predict the rate surprise (1a, 1b). This is consistent with the surprise depending on what was expected,
  which the text does not contain.
- The one nominal pass (2 primary) is **not a finding**. It is most likely a period effect: FOMC language became more
  neutral over 2008-2021 while the post-release premium changed, so the stance descriptors partly act as a clock. It fails
  when time is controlled for and it is not confirmed out of sample (29 validation events).
- Status: lead to re-test with a time control, on more FOMC events (for example 1994-2007 statements, which USMPD
  covers, if the text and price data can be built) or on the new data. Re-test rule fixed now: the same five descriptors,
  base = type + price context + surprise + linear time trend; HC3 Wald p < 0.025.
- Limits: in-sample explanatory regressions on 143 events; the surprise is a post-release outcome and not a forecast input;
  stance classifier trained on FOMC sentences with the label order assumed; no Fed speeches or testimony (not in USMPD).
