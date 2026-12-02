# Why published text gains did not appear here, and a structural redesign test: daily news-embedding panel (null)

Owner: Zhaohan Liu. Exploratory, validation only, written December 2. Script `scripts/run_camef_daily_embedding_panel.py`
(design, primary tests and decision rule are in its docstring, fixed before the first run). Metrics:
`metrics_roberta.json`, `metrics_qwen.json`. Cohort `CAMEF-C1DS-NEXTRV-v1`: 8,462 event summaries, train events to 2017-10-04,
validation events 2017-10-11 to 2021-01-05, test events never opened. Embeddings: frozen RoBERTa-large (primary) and
Qwen2.5-7B (repeat), first 800 words of each summary. Sources of the literature notes are search-result abstracts and excerpts,
not full reading; claims about those papers are limited to what the excerpts state.

## Question

The synthesis (`results/text-signal-synthesis-v1`) found no text gain. Why do other papers report gains, and does a model
structure closer to what they do change the result?

## What the literature says (abstract-level evidence)

| source | setting | where the gain comes from | implication for this project |
|---|---|---|---|
| Information Content of News Embeddings (arXiv 2611.33458) | firm news embeddings, returns | at short horizons event categories explain most of the embedding forecast, and the historical average return after each category beats it; long-horizon gains are firm identity, historical level and pretraining memory | a no-text baseline must contain event category; ours does |
| Same Company, Same Signal (ACL Findings 2025) | earnings-call transcripts, post-earnings volatility | transcript embeddings mostly encode ticker identity; training-free same-ticker history beats all transcript models | identity and history, not content |
| More Mentions, Less Information? (arXiv 2610.25468) | Reddit embeddings, 202,145 stock-days | adding embeddings to HAR gives +1.22% MSE; shuffling the day-to-text pairing removes most of it; not distinguishable from zero in 2020-2022 | even with 200k rows the real effect is about 1%; alignment shuffle is the right control |
| REST-TS (arXiv 2606.19413) vs Semantics or Structure (arXiv 2608.22321) | Time-MMD multimodal TSF | residual-exclusive supervision raises text use; an independent audit finds empty, shuffled or foreign text moves MSE by under 0.5% and the apparent gains of TaTS and MM-TSFlib are explained by a co-shipped numeric column | benchmark gains do not show that text content is used; we already run the REST-TS-style reader |
| Lopez-Lira and Tang (JFE 2026); Detecting Lookahead Bias (arXiv 2512.23847) | firm headlines, next-day returns | initial reaction is predictable, drift is small and decays (Sharpe 6.54 in 2021Q4 to 1.22 in 2024); in-sample gains are inflated on firm-days the LLM has memorised | post-cutoff, decaying; many firms per day |
| Wang (MPRA 130358, 2026) | 211 FOMC statements, 30-minute Treasury changes | statement-text innovation adds nothing once the futures-implied surprise is controlled (joint p = 0.439, effects within +-1 bp) | matches our Fed result |
| Yang, Xing, Zhang (SSRN 7519200) | FOMC semantic novelty | no same-minute return effect; novelty predicts financial stress 5-10 days later, only in high-stress states (-22% to -23% MSE vs a benchmark) | state-dependent, multi-day, novelty not level: tested below |
| Feng, He, Liu, Wang (SSRN 7477639); Sokol (ECB 2026) | daily WSJ news and yields; Bloomberg Fed headlines for macro forecasts | signed coverage adds up to 1.10 points of daily R2 beyond curve controls; headline PCs improve inflation, unemployment and yield forecasts | many documents per day, direction labelled by an LLM, monthly horizon |

Reading: the published gains that survive controls are small (about 1% of MSE), need hundreds of thousands of firm-days or many
headlines per day, or work through category, identity and history, which our no-text baselines already include. Our Fed cohort
has 171 training rows and one asset.

## Test: structure borrowed from that literature

Sessions with FRED DGS2, DGS10 and VIXCLS, 2,998 sessions. Targets: change of the 2-year yield, 10-year yield, 2s10s slope and
log VIX over the next h sessions (h = 1, 5), standardised by training deviation. Baseline: ridge on lagged changes, levels,
day of week, per-category event counts and a 5-session count. Text arms predict the baseline residual: `level` (PCA-16 of the
session's mean event embedding), `dev` (embedding minus the previous 22 sessions' mean: novelty), `pls` (PLS on PCA-64, four
targets jointly), `gate_lvl` / `gate_dev` (text x high-stress indicator, VIX above its training 67th percentile, 20.98).
Training 2,439 / validation 557 sessions at h = 1 (2,435 / 553 at h = 5). A text-shifted control (100 draws) and a 10-block
bootstrap interval are used; Bonferroni 2 for the two pre-specified primaries.

| pre-specified primary | RoBERTa-large gain (97.5% interval, standardised MSE units) | Qwen2.5-7B |
|---|---|---|
| P1 `pls`, h = 1, mean of four targets | -0.10% [-0.0169, +0.0154] | -1.67% [-0.0320, +0.0095] |
| P2 `gate_dev`, h = 5, log VIX | +0.06% [-0.0021, +0.0037] | -0.15% [-0.0070, +0.0028] |

**Both primaries fail for both encoders.** Ridge cross-validation chose the largest penalty (10,000) in almost every text arm,
i.e. the training data themselves show no text signal.

Ablations (63 arms per encoder, 126 in total): four have a 95% interval above zero and a gain above the control's 95th
percentile, all at h = 1 and all tiny: RoBERTa `gate_lvl` for the 2-year yield +0.71%; Qwen `level` for log VIX +0.19%, `dev`
(four targets) +0.27%, `dev` for log VIX +0.25%. Four of 126 is within what chance gives, none is a primary test, none appears
under both encoders. Leads at most.

Same-session explanatory control (h = 0: the session's own change in yields and VIX against the text of that session; not a
forecast): no arm has an interval above zero for either encoder (RoBERTa `level` -0.20%, `pls` -3.28% with the interval
entirely below zero; Qwen `pls` +0.76%).

## Reading

- The redesign (category baseline, novelty instead of level, stress gating, multi-target pooling, two encoders) does not produce a
  text gain on CAMEF. The literature's one directly relevant positive (novelty x stress) is not reproduced here; it was tested on FOMC
  statements with a stress index target and recursive forecasting, not on CAMEF daily means.
- The same-session control matters: a frozen sentence-mean embedding with a ridge readout cannot explain the concurrent daily
  moves either. So this readout cannot detect the news direction that moves yields at all, and the forecasting nulls say little
  beyond "not with this readout". The earlier planted-signal test fits this reading: a signal has to be linear in the embedding
  to be found.
- Daily yield and VIX changes are dominated by many other news items; the CAMEF summaries cover only a few events per session
  (mean 2.5 on event days).

## Limits

- One news source, LLM-written summaries with dates only; first 800 words; frozen encoders; no fine-tuning; no direction labels
  from an LLM judge (as in Feng et al.), no firm cross-section, no monthly horizon.
- Correction (found December 2 while extending the test): the local yield files `fred/DGS2.csv` and `DGS10.csv` end on
  2019-12-31, so the scored validation sessions run from 2017-10 to 2019-12 and do **not** include 2020, although the CAMEF
  validation events continue to 2021-01-05. An earlier version of this note said the 2020 regime was included; that was wrong.
  Baseline standardised errors below one reflect lower validation yield variance than the training years, not high baseline R2.
  The 2020 window was not scored in this note; see `results/camef-direction-crosssection-v1` for a run with yields to 2020-12.
- Hyper-parameters chosen on train; validation scored once per arm; 126 arms are not corrected for multiplicity beyond the two
  primaries.
- Not run: tuned-encoder embeddings (not cached for CAMEF events), sentence-level direction scoring with an LLM, a
  cross-section of sectors or firms, longer horizons.

## What this means for the next design

1. The one structural ingredient that every positive paper has and we lack is a large cross-section (thousands of firm-days or
   many headlines per day). That needs new data (sector or stock returns around the same events), not a new loss.
2. A readout that can see direction: an LLM-scored signed impact per event (as in Feng et al. and Lopez-Lira and Tang), then test
   whether it explains same-session moves (positive control) before any forecast.
3. State dependence and multi-day horizons are worth testing on a stress target with FOMC text (the Yang et al. design) rather
   than on daily yields.
4. Any new test needs a pre-specified alignment-shuffle control and an event-category baseline.
