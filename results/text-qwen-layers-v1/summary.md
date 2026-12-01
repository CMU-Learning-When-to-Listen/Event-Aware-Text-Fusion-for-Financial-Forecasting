# Frozen Qwen2.5-7B: intermediate layers and a market-surprise prompt (Fed and CAMEF, exploratory, negative)

Question: is the last-layer mean of Qwen2.5-7B the wrong place to read the text? `scripts/embed_qwen_layers.py` writes, per
document, the mean-pooled hidden state of layers 12/16/20/24/28 (`mean_L*`) and the last-token state at the same layers after a
fixed prompt asking whether the news is hawkish/dovish/neutral relative to expectations and how surprising it is
(`prompt_L*`); first 1,024 text tokens. Nothing is tuned on prices. Each of the 10 vectors goes through the generic kit
(`scripts/run_text_ridge_kit.py`: `base` = event type + price context; PCA of the vector with k in 8/32/128 and ridge alpha
by date-blocked 5-fold CV on train; validation scored once; 100 text-permuted-within-type training controls; 10-date block
bootstrap). Test never read. Metrics: `metrics_*.json`.

Fed `FED-PXTX-ALL-REL5-v2` train 171 / validation 149 (statements `stmt_20081029a`, `stmt_20140430a` dropped), targets
`premium20`, `premium30`. CAMEF `CAMEF-C1DS-NEXTRV-v1`: next-session surprise (train 6,160 / val 2,302), same-session surprise
(4,913 / 1,865); texts are the first 800 words of the LLM summaries.

## Result (validation gain in MSE over `base`; 10-date interval)

| target | validation baseline MSE | best of the 10 vectors | sets with interval above zero | sets clearly worse than `base` (interval below zero) |
|---|---:|---|---:|---|
| Fed `premium20` | 0.374 | `prompt_L12` +0.0071 [-0.044, +0.058] | 0 / 10 | `mean_L12/16/20/24` clearly negative (-0.07 to -0.08) |
| Fed `premium30` | 0.367 | `prompt_L12` +0.0280 [-0.026, +0.085] | 0 / 10 | `mean_L12/16/20/24`, `prompt_L24/28` negative |
| CAMEF next-session | 0.119 | `prompt_L24` +0.0004 [-0.0020, +0.0026] | 0 / 10 | all `mean_*` -0.001 to -0.0025 |
| CAMEF same-session | 0.110 | `prompt_L28` +0.0005 [+0.0001, +0.0010] | 1 / 10 | none |

## Reading

- No layer and no prompt gives a text effect. 1 of 40 vector-by-target tests has an interval above zero (CAMEF same-session
  `prompt_L28`, +0.0005, 0.4% of the baseline MSE); with 40 tests at a 2.5% one-sided level one is expected by chance, and
  Bonferroni would be 0.00125 per test. It is not a finding and not a lead worth chasing unless it reproduces on new data.
- On Fed (171 training events) the high-dimensional vectors are worse than `base` by 0.07-0.1 (20-30% of the baseline MSE): the
  ridge fit memorises the training statements; the permuted control is equally negative, so this is overfitting, not
  anti-signal.
- On Fed the few positive point estimates (`prompt_L12`, `mean_L28`, `prompt_L20` on `premium30`) all have intervals that include
  zero (width up to 0.1), and the permuted-text control has a similar spread.
- Limits: the 10 vectors per target are reported in full with no layer chosen on validation (the kit chooses PCA size and alpha
  only); one fixed prompt; first 1,024 tokens; Fed has 149 validation events, so only large effects are detectable
  (`results/text-signal-power-v1`); CAMEF texts are LLM summaries with a date only.
