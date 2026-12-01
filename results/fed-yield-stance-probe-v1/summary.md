# Stance score vs 5-year yield reaction on Fed releases (pre-specified probe, negative / underpowered)

Question: the S&P 500 may be the wrong target for policy text (Doh-Song-Yang find the main effect in short rates). Does
the stance score of a release relate to the 5-year Treasury yield reaction around it?

Data: `FED-PXTX-ALL-REL5-v2` train and validation releases (test never opened) joined to the 5-minute `USGG5YR` series
(from 2012-12-31). Coverage: train 130 of 171 releases (those from 2013 on), validation 149 of 149.
Timestamps are Eastern time (the 2013-09-18 14:00 FOMC jump of about 13 bp appears in the bar labelled 14:00).
Reaction `dy30` (bp) = Close of the 5-minute bar starting 25 minutes after the release's bar minus the Close of the bar ending
at the release's bar start. This window includes the immediate reaction, unlike the 20/30-minute S&P target, which starts
5 minutes after the release.

Features fixed in advance: `tone` (mean hawkish minus dovish probability over the release's sentences; stance extractor
RoBERTa-large fine-tuned on public FOMC sentences, mean of 3 seeds; label order assumed 0 dovish, 1 hawkish) and
`tone - previous` (same type). Spearman correlation with a 5,000-draw permutation p-value. No model was fitted; 4 tests,
no multiplicity correction. Script: `scripts/run_fed_yield_stance_probe.py`; numbers in `metrics.json`.

| group | n (train + val) | mean abs `dy30` | feature | Spearman | permutation p |
|---|---:|---:|---|---:|---:|
| FOMC statements | 68 (50 + 18) | 3.13 bp | tone | -0.050 | 0.69 |
| FOMC statements | 68 | | tone - previous | +0.042 | 0.73 |
| FOMC minutes | 36 (25 + 11) | 1.34 bp | tone | -0.220 | 0.20 |
| FOMC minutes | 36 | | tone - previous | +0.168 | 0.33 |

## Reading

- The 5-year yield does react much more to FOMC statements (mean absolute 3.1 bp) than to speeches (0.6 bp), so the
  target carries event information that the S&P 500 window did not show.
- No relation between the stance score and the signed yield reaction: all four correlations are small and far from
  significant.
- Power is low: 68 statements and 36 minutes. A correlation of about 0.3 would be needed to be detectable with 80% power
  at n = 68; the reserved test statements are not used here. The set of FOMC statements itself is limited to about
  130 meetings, so more data for this group cannot come from more statements.
- The stance extractor reads sentence-level tone and the FOMC statements are largely repeated boilerplate; the yield
  reaction also depends on what the market expected, which is not in the text (no expectations data in the cohort).
  Either can explain a null; this probe cannot tell them apart.
