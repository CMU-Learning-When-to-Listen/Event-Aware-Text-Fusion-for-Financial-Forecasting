# Original BLS release text vs the numerical surprise: M3 (text) vs M2 (surprise) (exploratory, negative)

Scripts: `fetch_bls_release_text.py`, `embed_release_text.py`, `run_ffx_macro_text.py` (design and decision rule in its
docstring, fixed before running; builds on `run_ffx_macro_surprise.py`, see `results/ffx-macro-surprise-v1`).
Text: original BLS archive pages (`bls.gov/news.release/archives/<series>_<MMDDYYYY>.htm`) of the Employment Situation, CPI
and PPI, 2008-2024: 609 of 612 releases fetched (the three January 2008 pages return 404), 609 distinct texts; the
narrative opening up to the first table, at most 8,000 characters (not committed). Frozen RoBERTa-large and FinBERT
embeddings (chunks of 300 words, mean-pooled), PCA(4) per series fitted on training releases plus novelty vs the previous
release of the same series. The release text states the actual numbers; the surprise (actual - Forex Factory consensus) is
already in M2, so M3 tests only what the wording adds.
Split: train 2008-2015, validation 2016-2019 (454 sessions, 144 with a BLS release), scored once. Standardised surprises
clipped at +-5 SD (needed since 2020). 2020 onward not used in this run.

## Result (validation MSE, days with at least one of the three releases; M3 gain over M2, positive = text helps)

| encoder | target | M2 MSE | M3 MSE | gain | 95% interval | permuted control mean / p95 |
|---|---|---:|---:|---:|---|---|
| RoBERTa-large | 2-year yield (bp) **primary** | 11.85 | 13.19 | -1.34 (-11.3%) | [-2.63, -0.04] | -0.87 / +0.05 |
| RoBERTa-large | 5-year yield | 16.99 | 18.73 | -1.74 (-10.3%) | [-4.00, +0.41] | -0.66 / +0.75 |
| RoBERTa-large | S&P 500 return | 7830 | 7803 | +26 (+0.3%) | [-493, +507] | -346 / +16 |
| RoBERTa-large | volatility surprise | 0.107 | 0.108 | -0.001 (-0.8%) | [-0.005, +0.002] | -0.001 / +0.002 |
| FinBERT | 2-year yield **primary** | 11.85 | 12.77 | -0.92 (-7.8%) | [-2.08, +0.27] | -0.76 / +0.04 |
| FinBERT | 5-year yield | 16.99 | 21.69 | -4.70 (-27.6%) | [-8.52, -1.66] | -2.95 / -0.52 |
| FinBERT | S&P 500 return | 7830 | 7975 | -145 (-1.9%) | [-587, +259] | -301 / +36 |
| FinBERT | volatility surprise | 0.107 | 0.110 | -2.9% | [-0.008, +0.001] | -0.001 / +0.002 |

## Reading

- The primary test fails for both encoders: adding the text makes the 2-year-yield forecast worse (RoBERTa-large interval
  entirely below zero). No target shows a gain above the permuted control. Text adds nothing beyond the numerical surprise
  here; the extra 15-20 columns mostly add variance with 917 training days.
- No confirmation run on 2020-2024 was made: the pre-specified primary did not show a lead.
- Limits: only three release families have official text here (retail sales is Census, ISM is private, claims, GDP and PCE
  were not fetched); the narrative opening is cut at 8,000 characters and 15 Employment Situation texts are cut early
  (under 800 characters); PCA(4) per series is a coarse summary; the M2 gain it builds on is itself not established
  (`results/ffx-macro-surprise-v1`).

## Extension: five official-text families (BLS + BEA)

Added the original BEA release text (`fetch_bea_release_text.py`: GDP advance estimates, 62 releases 2009-2024; Personal
Income and Outlays, 200 releases 2008-2024; release date from the "EMBARGOED UNTIL" line of each page; dates are weekdays,
one duplicate date dropped) to the BLS text: 870 releases in `official_text_v1.jsonl` (not committed). Same
pre-specified primary (2-year yield, M3 vs M2, days with at least one of the five releases: 205 of 454 validation days).

| encoder | target | M2 MSE | M3 MSE | gain | 95% interval | permuted control mean / p95 |
|---|---|---:|---:|---:|---|---|
| RoBERTa-large | 2-year yield **primary** | 11.91 | 12.70 | -0.79 (-6.6%) | [-1.95, +0.36] | -0.55 / +0.15 |
| RoBERTa-large | 5-year yield | 17.01 | 17.56 | -0.54 (-3.2%) | [-2.19, +1.07] | -0.13 / +0.91 |
| RoBERTa-large | S&P 500 return | 7246 | 7224 | +22 (+0.3%) | [-317, +344] | -375 / -55 |
| RoBERTa-large | volatility surprise | 0.104 | 0.106 | -1.7% | [-0.005, +0.001] | -0.002 / +0.001 |
| FinBERT | 2-year yield **primary** | 11.91 | 12.28 | -0.38 (-3.2%) | [-1.34, +0.61] | -0.70 / +0.04 |
| FinBERT | 5-year yield | 17.01 | 17.50 | -2.9% | [-2.31, +1.18] | -0.62 / +0.74 |
| FinBERT | S&P 500 return | 7246 | 7405 | -159 (-2.2%) | [-562, +258] | -532 / -119 |
| FinBERT | volatility surprise | 0.104 | 0.109 | -4.8% | [-0.010, -0.001] | -0.002 / +0.001 |

Reading: unchanged. The text does not improve the 2-year yield, 5-year yield or volatility forecasts beyond the numerical
surprise; the single positive point estimate (S&P 500 with RoBERTa-large, +0.3%) has an interval of several hundred MSE
units around it. The primary fails for both encoders; no 2020-2024 confirmation was made.
Not included: weekly unemployment claims text. The DOL archive pattern `oui.doleta.gov/press/<year>/<MMDDYY>.pdf` returns
pages only from 2014-04 (558 of 850 releases fetched; 2008-2013 return 404), too few training rows before 2016. Retail
sales (Census) and ISM (private) have no official text here.
Files: `metrics_5families_roberta.json`, `metrics_5families_finbert.json` (script default `--series` is the first three
families; the five-family run used `--series empsit,cpi,ppi,gdp_adv,pce`).
