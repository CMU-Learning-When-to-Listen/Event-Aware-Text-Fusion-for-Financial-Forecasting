# Does text add to price forecasts? Synthesis of the text-signal experiments (negative overall)

Owner: Zhaohan Liu (branch `joye/post-announcement-volatility`). Compiled from the committed result folders named below;
every number is copied from those folders' summaries or result files. Everything here is exploratory and validation-only:
no row of the reserved Fed `test.jsonl`, the CAMEF test events or any other test split was read, and none of the cohorts is
team-certified. This is a record of what was tried and what it can and cannot rule out, not a claim that text is uninformative.

## Summary

After the finding that matched and shuffled text give the same GS-Fuse forecasts, we asked whether text helps when the
target, the reader or the data change. Across three data sets (Fed releases, CAMEF event summaries, official US macro
releases), three kinds of target (post-release volatility surprise, signed returns, daily yield changes) and four readers
(frozen embeddings with ridge, residual-exclusive reader, end-to-end LoRA, tuned stance extractor), **no pre-specified
primary test found a text gain over its no-text reference.** The few positive-looking cells are ablations that fail their own
controls or disappear under a time control; they are listed as leads to re-test, not findings.

## What was tested

| line | cohort | text | target | folder |
|---|---|---|---|---|
| Extractor | public FOMC sentences (Shah et al., ACL 2023), official and temporal splits | sentences | hawkish / dovish / neutral | `fomc-stance-extractor-v1` |
| Fed, volatility | `FED-PX-REL5-v1` (978 train / 207 val), price only | none | post-release volatility | `fed-spx-post-release-vol-v1` |
| Fed, transfer | `FED-PXTX-ALL-REL5-v2` (171 train / 149 val) | `model_text` | volatility surprise (premium over the ordinary-day model) | `fed-text-vol-transfer-v1` |
| Fed, reader | same | same | same | `fed-text-residual-reader-v1` |
| Fed, fixed references | same | TF-IDF, frozen Qwen | price MAE | `fed-text-information-v1` |
| Fed, rate surprise | 143 statements and minutes of the same cohort | stance descriptors | USMPD policy surprise, then volatility premium | `fomc-surprise-text-v1` |
| CAMEF | `CAMEF-C1DS-NEXTRV-v1` (4,913 train / 1,865 val events) | LLM event summaries | next- and same-session volatility surprise, signed return | `camef-text-nextrv-v1`, `camef-residual-reader-v1` |
| CAMEF, multi-day | same | daily counts and stance | 1/5/22-session volatility | `camef-multiday-vol-v1` |
| CAMEF, power | same | planted signal | recovery of a known text effect | `camef-planted-signal-v1` |
| Macro, expectations | `FFX-USMACRO-DAILY-v1` (2008-2019; check 2020-2024) | none | 2-/5-year yield change, S&P 500 return, volatility surprise | `forexfactory-calendar-audit-v1`, `ffx-macro-surprise-v1` |
| Macro, text | same | original BLS and BEA release text | same | `ffx-macro-text-v1` |

## 1. Reading the text works; using it for prices does not

The stance-extractor study separates the reader from the market. Test macro-F1 on the FOMC-sentence data (labels carry no price
information); headline runs are 10 fresh seeds (Llama arms, from `overnight_results.jsonl`) or 5 fresh seeds (reference arms, from
`anchor_results_full.jsonl`); the hyper-parameters of the Llama arms were chosen on a dev split only.

| arm | official split | temporal split (train <= 2015, test >= 2016) |
|---|---:|---:|
| Llama-3.2-1B frozen probe | 0.575 | 0.547 |
| Llama-3.2-1B frozen Q-Former reader | 0.575 | 0.544 |
| Llama-3.2-1B LoRA | 0.635 | 0.627 |
| Qwen2.5-7B frozen probe / LoRA | 0.600 / 0.652 | 0.578 / 0.639 |
| FinBERT full fine-tune | 0.622 | 0.573 |
| **RoBERTa-large full fine-tune** | **0.697** | **0.677** |
| Llama-3.2-1B LoRA on shuffled labels (control) | 0.331 | 0.322 |

Tuning the encoder helps extraction (about +6 points over a frozen probe), a Q-Former reader adds nothing over a probe, and the
shuffled-label control is at chance. The tuned RoBERTa-large was then used as the sentence reader in the market tests below.

## 2. Fed releases: no text gain

- Volatility is predictable from pre-release volatility, not from the clock (`fed-spx-post-release-vol-v1`: log-RV30 R2 -0.003
  for the train median, +0.422 with pre-release volatility).
- `fed-text-vol-transfer-v1`: event type alone gives validation R2 0.49 / 0.43 on the premium. Adding stance, surface, frozen or
  tuned-embedding features changes squared error by -0.080 to +0.007 on the premium (positive = better), with every interval
  including zero or lying below it; the real stance features are inside the range of the shuffled control.
- `fed-text-residual-reader-v1` (`premium_h = b[type] + g(reader(text))`, text supervised only by the residual; baseline
  validation MSE 0.373): both pre-registered primary arms have gains of +0.0012 (`A:tuned/res+aux+align`) and +0.0011
  (`B:res+aux+align`), intervals including zero. In training-set cross-validation no Stage A arm beat the baseline; the
  end-to-end early-stopping rule chose epoch 0 (no text) in 42-45% of seeds.
- `fomc-surprise-text-v1`: stance does not predict the USMPD rate surprise (p = 0.72). One nominal pass (stance explains the
  volatility premium given the surprise, p = 0.007) is a calendar effect: p = 0.43 with a linear time trend.
- `fed-text-information-v1`: TF-IDF and frozen Qwen embeddings show no MAE advantage over event metadata on the same
  149 validation releases (mean MAE 18.29 vs 18.38-18.40 bp).

## 3. CAMEF event summaries (about 36 times the Fed sample): no text gain

- `camef-text-nextrv-v1`: frozen RoBERTa-large and Qwen2.5-7B embeddings add nothing to the volatility surprise (all intervals
  include zero; event type and context already leave validation R2 near zero). Signed returns: no feature set beats the base
  with an interval above zero.
- `camef-residual-reader-v1`: gains of +0.0000 to +0.0008 on a baseline MSE of 0.111, all intervals including zero; one paired
  real-minus-shuffled contrast (`A:tuned/res+align`) has a lower bound of +0.0001 (0.1% of the baseline), one of eight arms.
- `camef-multiday-vol-v1`: both pre-specified primary tests (`both`, h = 5 and h = 22) are negative in the joint-ridge design
  (-24.6%, -22.1%) and include zero in the residual design (-9.3%, -11.4%).
- Power (`camef-planted-signal-v1`): the plain residual reader (`res`) finds a planted signal worth 2% of the residual variance in
  3 of 3 plantings (about 40% of the ceiling recovered); the pre-registered `res+aux+align` arms missed all three 2% plants and
  found a 5% plant in 1-2 of 3. So the CAMEF null of the plain reader excludes linear text effects of about 2% of residual
  variance, while the Fed null (171 training rows, primary arms with the extra objectives) constrains much less; the same summary
  cites a 5% requirement from `results/text-signal-power-v1`.

## 4. Macro releases: numerical surprise is suggestive, text adds nothing

- `ffx-macro-surprise-v1` (actual minus Forex Factory consensus; validation 2016-2019, 454 sessions): M2 vs M1 gain for the
  2-year yield change +0.94 (+7.1%), 95% interval [-0.07, +2.05] (above its permuted control's 95th percentile, +0.21); 5-year
  +2.7%, S&P 500 return -1.0%, volatility surprise +0.7%. On 2020-01 to 2024-04 the frozen specification breaks (March-June 2020
  claims surprises are hundreds of standard deviations); with a post-hoc +-5 SD clip the 2-year gain is +0.5% [-3.76, +4.35]
  (+5.4% [-1.01, +8.35] scoring from 2021). **Not confirmed.**
- `ffx-macro-text-v1` (primary: M3 text vs M2 surprise, 2-year yield, days with a release; frozen RoBERTa-large / FinBERT,
  PCA(4) per release family plus novelty): Employment Situation, CPI, PPI text: -11.3% (RoBERTa-large, interval [-2.63, -0.04])
  and -7.8% (FinBERT). Adding BEA GDP-advance and Personal Income and Outlays text (870 releases): -6.6% [-1.95, +0.36] and -3.2%
  [-1.34, +0.61]. No target beats its permuted control; no 2020-2024 confirmation was run because the primary showed no lead.

## Leads, not findings (to re-test on data that was in none of these tests)

1. Fed cohort, `A:frozen/res+aux`: gain +0.0085, interval [+0.0002, +0.0174] (about 2% of baseline MSE), and
   `A:frozen/res+aux+align` real-minus-shuffled contrast [+0.0005, +0.0172]; two of eleven arms, no multiplicity correction, worse than the
   baseline in training-set cross-validation. The re-test rule is in `docs/experiments/TEXT_SIGNAL_RETEST_PREREG.md` (draft by
   another session; its primary reader arm is now `A:frozen/res`, because the planted-signal test showed `res+aux+align` has less
   power than `res`).
2. CAMEF, Qwen2.5-7B on the same-session signed return: +0.0088, interval [-0.0009, +0.0179].
3. Numerical consensus surprise for the 2-year yield: same sign before and after 2020, indistinguishable from zero in both.
4. CAMEF event counts at the 22-session horizon (+4.6% in the joint design, -0.5% in the residual design): probably collection
   coverage.

## What would change the conclusion

- More independent releases: the Fed cohort has 171 training rows and little power for a 2% effect.
- Text carrying information not already in prices at the decision time (pre-release views or a source that leads the market).
- A target where the numerical reference already works and is confirmed first (the 2-year yield is the only candidate, and its
  M2 gain is not yet reliable); a text arm needs a solid reference to improve on.

## Limits that apply to every line above

- Frozen or lightly tuned encoders with pooled sentence vectors; non-linear and longer-context readers were not exhausted.
- The stance extractor was trained on FOMC sentences and applied to speeches, CAMEF summaries and macro releases; label order
  assumed from the dataset card.
- CAMEF summaries are LLM-written and carry only a date; wording may include later information.
- Some designs were chosen after seeing a neighbouring result (marked in each summary); only the pre-specified primary tests
  are counted in the summary above.
- Validation sets are reused across arms; intervals are 10-date or 10-day block bootstraps conditional on the fixed candidates
  and do not correct for the whole programme.
- Not run: GS-Fuse itself with a changed objective; NY Fed Survey of Primary Dealers expectations (files downloaded locally, not
  parsed); weekly claims text (DOL archive reachable only from 2014-04, 558 of 850 releases); Census and ISM text (no official
  text source).

## Reproduction

Scripts are in `scripts/`: `run_fomc_stance_extractor.py`, `run_fomc_stance_overnight.py`, `run_fomc_stance_anchor.py`,
`run_fed_spx_post_release_vol.py`, `score_fed_text_stance.py`, `run_fed_text_vol_transfer.py`,
`build_fed_text_residual_targets.py`, `fedresid_cache.py`, `run_fed_text_residual.py`, `run_fomc_surprise_text.py`,
`run_camef_text_vol.py`, `run_camef_multiday_vol.py`, `run_ffx_macro_surprise.py`, `fetch_bls_release_text.py`,
`fetch_bea_release_text.py`, `fetch_dol_claims_text.py`, `embed_release_text.py`, `run_ffx_macro_text.py`. Source text (Fed
releases, BLS and BEA pages, CAMEF summaries) is not in git; the Fed files were checked against the recorded `jsonl_sha256`
values.
