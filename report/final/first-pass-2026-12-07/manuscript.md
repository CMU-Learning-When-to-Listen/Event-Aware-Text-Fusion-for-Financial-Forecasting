# Learning When to Listen:

# Where Should Text Enter a Neural Forecaster?

Yuening Lyu (Nicole), Adaeze Ilodianya (Adaeze), Ziyun Chen (Jessica), Zhaohan Liu (Joye)

Carnegie Mellon University | 11-785 | Team 23

FIRST-PASS MANUSCRIPT: December 7, 2026. Draft for author revision, typesetting and submission. The rubric tracker and author review notes are working material to remove before submission. Source links support verification and can become formal citations in the course template.

## Abstract

Can announcement text improve a forecast once recent market prices are known? We study S&P 500 returns over the next half-hour, starting five minutes after a Federal Reserve release. We began with a GS-Fuse reproduction, where an audit found extensive train–test price-window overlap and uncertain article timing. We then tested alternative fusion mechanisms and built a staged predictor that adds metadata and text corrections to a frozen price forecast. Text-head fitting error fell from 27.13 to 2.57 basis points, while error on later selection events rose from 13.65 to 16.91. We therefore selected the starting checkpoint, whose text correction is zero. The selected price forecast's small, uncertain advantage on 142 repeatedly exposed development documents reversed on eight frozen 2026 release dates. The tested recipes yielded no reliable incremental text gain. Our contribution is a documented evaluation audit and a set of matched comparisons that distinguish fitting the announcements from improving forecasts on later events.

## 1. Introduction

A central-bank announcement can change an investor's view of future policy, but recent prices may already reflect part of that information. We ask whether reading the announcement improves a forecast after observing the first five-minute market reaction. For example, after a 2:00 p.m. release, we use prices through 2:05 p.m. to forecast subsequent S&P 500 returns. The comparison matters because adding a language encoder introduces substantial complexity; that complexity is useful only if forecast accuracy improves over matched price-only and release-metadata references.

We began with GS-Fuse [1], which combines time-series and language representations through learned fusion. We initially asked whether its gate responded to useful event information and whether richer fusion operators improved prediction. During reproduction, we found that 90.7% of test events in our positional split shared an identical price window with a training event. An article's assigned date could also precede publication. Substituting other articles preserved most of the measured gain, making the apparent text benefit difficult to interpret. These findings apply to our reproduction and its loader. Assessing the original authors' other experiments would require separate verification.

We organized the study around three questions. Could the reproduced evaluation distinguish useful article content from shared price histories? Would pooling, attention or event-token adaptation improve matched forecasts? Could a separate text correction improve a strong price and metadata reference? These questions connect the historical reproduction to the final Fed study. We keep their populations and endpoints separate when reporting the answers.

We contribute an audit of our reproduced benchmark, comparisons of several text-entry mechanisms and a staged design that makes the additional text forecast explicit. The final design combines existing Transformer and residual-learning components; its value here is the controlled comparison it enables. Our conclusions concern the tested recipes and data conditions. [Project trajectory and attribution](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/report/final/meeting-brief/history-review.md).

For the final recipe, we prespecified a development target of a 5% relative reduction in primary MAE versus the frozen metadata reference, with both five- and ten-date paired intervals favoring Text. We missed that target: the selected text correction was zero. This was an engineering advancement criterion, distinct from independent confirmation or trading value. [Prespecified final-recipe protocol](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/experiments/volatility-semantic-innovation-v1/README.md).

## 2. Related work and background

Event-aware forecasting. In CAMEF [2] and GS-Fuse [1], the authors combine announcements with numerical market histories. We use that benchmark lineage and begin with the GS-Fuse architecture. Our empirical question concerns predictive improvement from matched text. Establishing an economic causal effect of a policy announcement would require additional assumptions beyond a learned gate or an error-reduction training target [12].

Representations and fusion. We use pretrained time-series representations from MOMENT [3] and frozen text features from language models such as Llama [6] and Qwen3 Embedding [7]. In BLIP-2 [4], the authors compress a variable-length token sequence into learned queries using a Q-Former. We adapt that approach and also examine specialized gates inspired by sparse mixture-of-experts routing [5]. With many paragraphs but comparatively few independent market outcomes, greater model capacity may increase the difficulty of generalization.

Price references and scale. We include simple and frozen price references following the approach of DLinear [10] and Chronos [11]. RevIN [8] and Non-stationary Transformers [9] address changes in numerical scale. Our local-volatility design draws on that work and combines input normalization, learned conditioning, output scaling and interval calibration. We evaluate these components together, so their individual effects remain unresolved.

Evaluation. Absolute forecast error measures return-error magnitude in interpretable units [13]. Directional hit rate measures how often the predicted sign is correct. We compare candidates on identical eligible rows and use paired date-block summaries where available. Shared price windows and multiple reports about one release reduce the number of independent observations. Repeated development-set inspection further limits how we interpret uncertainty.

## 3. Task, data and evaluation

### 3.1 From reproduction to a release-time task

The historical corpus distributed with GS-Fuse/CAMEF [1, 2] contains 331,256 five-minute S&P 500 OHLC bars spanning 2008–2024 and 11,647 event records in twelve groups: six scheduled-release categories and six news streams. For the reproduction, we use supplied text summaries, counterfactual rewrites and other-date reports. We narrowed the rebuilt task to Federal Reserve releases because official release records [14] provide a specific event time and source-linked text. This gives us a clearer intended information cutoff than a generic news-article date. Historical text-version uncertainty remains, as described below. File-lineage and hash checks identify the price input used; point-in-time vendor provenance remains unverified. [Price-source record](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/report/final/research-reset-draft.md).

In the historical reproduction, we used 35 five-minute OHLC observations to predict future OHLC paths, evaluated at 35, 70 and 140 steps. The positional loader assigned events to an 08:30 cutoff and split concatenated event folders. Because price histories overlapped across splits, we use these results to document implementation and diagnostic behavior. The screened C1 successor contains 6,167 training, 2,302 validation and 2,236 test events, with zero audited cross-split shared price bars. We removed identified date conflicts; publication times for the retained news remain uncertain. [Article-date audit](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/analysis/text_value/ARTICLE_DATE_AUDIT.md); [Screened split](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/splits/manifests/purged_split_c1_date_screen_v1.json).

For the final Fed task, let t be the recorded release time plus five minutes, rounded up to the five-minute grid. We supply the predictor with the 35 completed OHLC bars through the decision close. For a 2:00 p.m. release and a 2:05 p.m. decision, this includes the first reaction bar. We therefore evaluate post-release forecasting. Text's value before that first bar is observed remains untested. Figure 1 shows the information cutoff.

Figure 1 files: [SVG](figures/01-information-clock.svg) | [PNG](figures/01-information-clock.png)

Figure 1. Information clock for a 2:00 p.m. release. We use completed bars through the 2:05 p.m. decision to predict six subsequent cumulative returns. Primary endpoints are +20 and +30 minutes, corresponding to 2:25 and 2:35 p.m. This is a schematic diagram. We infer the bar-start convention; the exact historical release-time text version remains unverified.

### 3.2 Targets, weighting and splits

For event i and horizon h ∈ {5, 10, 15, 20, 25, 30} minutes, the target is y_(i,h) = 10⁴ log(C_(i,t+h)/C_(i,t)), where C is the closing price. Targets and reported errors are in basis points (bp); 1 bp = 0.01%. We express input OHLC values as log changes relative to the decision close and fit calibration only on the permitted training population. We exclude unsupported or discontinuous windows using calendar checks. [Target and clock implementation](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/data/decision_price_endpoints.py).

We score the mean of the 20- and 30-minute absolute errors. Each release instant receives total weight one, so multiple documents about one release count as one market reaction. If w_i is the inverse number of retained documents at that instant, the primary score is:

`MAE₂₀,₃₀ = Σ_i w_i [|y_(i,20) − ŷ_(i,20)| + |y_(i,30) − ŷ_(i,30)|] / (2 Σ_i w_i).`

A paired gain is MAE(reference) − MAE(candidate), so positive values favor the candidate. Persistence predicts y = 0 at every horizon. We also compare against training-fitted constant medians and numerical price references. All-six-horizon and quantile metrics are secondary outcomes; the signed-return endpoint above is primary.

| Experiment | Fitting / selection | Scoring population | Interpretation |
| --- | --- | --- | --- |
| Screened news R3 | 6,167 / 2,302 events | 2,236 test events; 845 dates | OHLC return MAE over 140 steps; text timing still uncertain. |
| Final native price stage | 144,244 / 36,032 windows | Selection is within original training era | Four-block price Transformer; full refit uses 205,201 windows. |
| Final native event stages | 114 / 56 documents | 170 paragraph-eligible training documents overall | Later selection within the training era; reused for checkpoint choice. |
| Final Fed development | Frozen full-training refit | 142 documents; 132 instants; 119 dates | 2019–2021 repeatedly exposed development; 7 of 149 excluded by source rules. |
| Conditional new-period check | No new fitting or selection | 8 releases on 8 dates in 2026 | Candidate/inputs fixed before outcomes; source assumptions remain. |

The final Fed experiment has three distinct steps. We first fit the event heads on 114 documents before 2018 and choose checkpoints on 56 later documents within the original training period. These counts result from intersecting the original 114/57 split with recoverable paragraph boundaries. We then transfer the selected training budgets to a refit on all 170 eligible training documents and score a separate, repeatedly exposed development cohort: 142 eligible documents from the original 149, covering 2019–2021. Finally, we evaluate the frozen forecasts on eight 2026 release dates under the stated source assumptions. Checkpoint selection and reused development have different roles; the latter is not independent confirmation. The 5,359 text paragraphs increase representation detail, while release dates and instants determine the independent market outcomes. [volatility-semantic-innovation-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/volatility-semantic-innovation-v1/summary.md).

### 3.3 Uncertainty and evidence boundaries

For the final reused-development comparisons, we use 2,000 paired circular date-block percentile resamples with fixed blocks of 5 and 10 dates. These intervals are conditional on the comparisons made and omit adjustment for project-wide selection and repeated inspection. For the eight-date check, we report 5,000 exploratory circular BASIC resamples with five-date blocks. Eight dates are insufficient for the predeclared ten-date interval. Historical article shuffles can draw donors from later dates, so we use them to measure input dependence only. Later Fed substitutions require an earlier same-type release.

## 4. Methods and optimization

### 4.1 Reproduction and alternative text-entry mechanisms

For the GS-Fuse reproduction, we combine a frozen MOMENT price encoder and frozen Llama representations with cross-modal attention, a learned fusion gate and a Transformer decoder. We implemented a four-expert top-two mixture gate and a 16-query Q-Former variant. The historical objective combines forecasting loss with gate supervision, alignment and counterfactual terms. The built-in time-series-only branch receives features that have already interacted with text. We therefore added inference-time input interventions and independently trained numerical references in later experiments. [GS-Fuse implementation](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/model/gs_fuse.py); [Fusion variants](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/model/variants.py).

We compare several ways to give the forecaster access to text. In the Treasury pilot, we test whether price queries attending to individual text features outperform a pooled text vector, with gates on and off. In the Fed early-fusion study, we test whether text benefits from entering inside the price network. We inject event tokens into a trainable copy of the final two price-Transformer blocks, with metadata-only and copied-tail-frozen comparisons. The final residual design addresses a different question: can text improve an already fixed price and metadata forecast? We report the studies separately because their tasks and training populations differ.

### 4.2 Volatility-aware staged residual design

We train the final predictor in stages to separate three sources of information. The price stage uses recent market history. The metadata stage can use release type and timing even when the words add nothing. The text stage must improve that combined reference through an explicit forecast correction. Freezing earlier stages keeps that reference fixed while we fit the next stage.

The final price architecture is a four-block, width-128 Transformer with four attention heads and feed-forward width 512. We linearly embed each OHLC bar and repeat one shared learned future-token template at six time-encoded positions. A shared readout produces the horizon medians. We mask attention from observed tokens to future tokens and exclude future targets from the inputs. Figure 2 shows the staged design.

Figure 2 files: [SVG](figures/02-staged-architecture.svg) | [PNG](figures/02-staged-architecture.png)

Figure 2. We train price, metadata and text stages in sequence, freezing earlier stages. We compute the text correction by subtracting a zero-semantics pass under identical context. Parameter counts exclude the frozen Qwen3 encoder. We selected zero training passes for metadata and text, so the final median prediction equals LocalPrice.

For LocalPrice, we compute recent Close-step RMS from adjacent five-minute observations. Let v be this value, v_floor its fitting-history positive tenth-percentile floor, and v_ref its fitting median. The local ratio is r = max(v, v_floor)/v_ref. We divide inputs by the fitted global input scale times r. We condition the tokens on a learned embedding of log r and multiply outputs by the fitted per-horizon target scale times r. For GlobalPrice, we set r = 1. Both variants begin with identical trainable tensors; we compare the complete scale and conditioning package.

After freezing the selected price stage, we fit a residual head on its six price states and 15 encoded metadata features: release category, weekday, release time, document length, prior-document availability and time gaps. For the semantic stage, we use frozen 1,024-dimensional Qwen3 paragraph vectors from current and eligible prior documents. We project these vectors to width 128 and add source, order and age encodings. Together with pooled current, prior and difference tokens, they form the semantic bank. We apply two cross-attention blocks with six price-conditioned queries to this bank.

The prediction is ŷ_h = ŷ_h^price + Δ_h^meta + Δ_h^text. The semantic increment is Δ_h^text = g_h(real semantics, z) − g_h(zero semantics, z), where z denotes fixed price/metadata context. We preserve the same slots, masks and ages in both passes. Subtracting the zero-semantics output removes any correction that the text stage would produce from context alone. Its contribution is exactly zero when the semantic vectors are zero. This construction makes the text-dependent increment explicit; whether it improves prediction is an empirical question. Earlier stages remain frozen during later fitting. [Final module definitions](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/model/volatility_innovation.py).

| Module | Input / output | Parameters | Optimized in |
| --- | --- | --- | --- |
| VolatilityPriceTransformer | [B,4,35] → median [B,6], quantiles [B,6,3], states [B,6,128] | 794,627 | Price stage |
| EventMetadataResidual | Price states + [B,15] metadata → 6 corrections | 35,331 | Metadata stage |
| SemanticInnovationResidual | Paragraph bank [B,P,1024] + price/metadata → 6 corrections | 563,842 | Text stage |
| Registered total | B: batch; P: variable paragraph count | 1,393,800 | Excludes frozen Qwen3-Embedding-0.6B |

We computed parameter counts from the public module constructors. The table lists registered forecast parameters separately from the pretrained text encoder and identifies which parameters we optimize at each stage. The event heads remain registered even when zero selected training passes leave their correction at zero.

### 4.3 Loss, sampling and selection

Let ρ_τ(u) = max(τu, (τ−1)u) be pinball loss, with u = y − q. The final objective is the weighted mean six-horizon median absolute error plus 0.25 times the mean outer-quantile pinball loss at τ ∈ {0.1, 0.9}, divided by a common positive training target scale s:

`L = {Σ_i w_i [(1/6)Σ_h |y_(i,h) − ŷ_(i,h)| + (0.25/12)Σ_h Σ_(τ∈{0.1,0.9}) ρ_τ(y_(i,h) − q_(i,h,τ))]} / (s Σ_i w_i).`

We weight price windows equally. Within each event mini-batch, we normalize release-instant weights; for full-cohort evaluation, we use the complete weights. We detach the median and features along the outer-quantile path, which blocks gradients from width supervision to the median representation along that path. We train on six horizons, select checkpoints using the 20/30-minute criterion and report interval metrics as secondary outcomes. [Price loss and training](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/scripts/run_volatility_price.py); [Event loss and training](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/scripts/run_semantic_innovation.py).

We train both price variants for 60 passes with batch size 2,048, AdamW learning rate 3×10⁻⁴, weight decay 0.01, gradient clipping at 1 and cosine scheduling. In the recorded GPU execution, parameters are FP32 with BF16 autocast. Each variant completes 4,260 updates. We select the earliest minimum six-horizon selection MAE: 12 passes for GlobalPrice and 9 for LocalPrice. We prespecified LocalPrice as the foundation for the semantic package before viewing the new-period outcomes.

We train each metadata and text stage for 200 passes with batch size 32, AdamW learning rate 10⁻³, weight decay 0.01 and clipping at 1. We use a 20-update warmup followed by cosine decay and form batches with seeded random permutations. The 114 fitting documents yield 800 updates per stage. We evaluate the initial zero correction and every ten passes, then select the earliest minimum weighted 20/30-minute MAE. Thus a stage can finish all 200 training passes yet return the initial checkpoint if every evaluated learned correction performs worse on selection events. We refit the price stages on all 205,201 allowed original-training windows for their locked pass counts. We transfer the selected event-stage budgets to all 170 eligible training documents. Both budgets are zero.

## 5. Results

### 5.1 Reproduction and screened controls

We completed the full-scale baseline and variant reproductions. At 140 steps, normalized test MSE values (×10⁻⁴) were 6.46 for persistence, 6.33 for GS-Fuse, 6.32 for the MoE variant and 6.33 for Q-Former. We measured these small differences under the overlapping positional split described in Section 3.1. The original training and interpretability outputs are available in the repository as execution records. [Original reproduction training curves](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/figures/interpretability/training_curves.png); [Historical report and tables](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/report/overleaf/main.tex).

After masking Q-Former padding, we measured a reduction in attention mass on padding from 34% to zero. The before/after forecasting runs also differed in execution conditions and used the old split, leaving the mask's effect on forecast accuracy unresolved. Likewise, a gate near one half is difficult to interpret after cross-attention has mixed price and text features. Estimating language's unique contribution requires matched forecasting comparisons.

On the screened C1 return task, Adaeze's R3 design scored 80.615 bp with matched articles and 80.618 bp with shuffled articles, versus 80.487 bp for zero return. The matched-shuffled relative gain was approximately 0.0037%, with a paired 95% interval from −0.0026% to +0.0104%. These values average four OHLC channels and 140 steps on 2,236 test events. The final Fed experiment uses a separate 20/30-minute endpoint. Under this R3 checkpoint and shuffle protocol, we measured little change when substituting the article. [adaeze-screened-r3-h200-v2](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/adaeze-screened-r3-h200-v2/summary.md).

### 5.2 Pooling, attention and early fusion

In the three-seed Treasury pilot, pooled text scored 11.787 bp and cross-attention 12.200 bp, while no change scored 9.950 bp. The cross-attention penalty relative to pooling was 0.413 bp without a gate and 0.166 bp with a gate. The paired descriptive ranges were [0.256, 0.557] and [0.096, 0.231] bp after averaging seeds and resampling the 12 validation statements. Pooling performed better in this small reused pilot; generalization beyond it remains uncertain. [compact-treasury-crossattention-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/compact-treasury-crossattention-v1/summary.md).

For the frozen Llama-3.1-8B pooled additive Fed arm, matched-text MAE was 16.058/20.408 bp at 20/30 minutes, versus 16.057/20.392 for its CNN reference on 149 releases. We selected an initial zero correction for two of the three seeds. These validation-selected results use a different population and price backbone from the final experiment. [fed-spx-text-llama31-8b-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-spx-text-llama31-8b-v1/summary.md).

In the full-refit joint early-fusion comparison on 149 exposed development documents, Price, Metadata and Text scored 18.296, 20.358 and 20.192 bp. Text improved on Metadata by 0.166 bp, with both five- and ten-date intervals spanning zero. It performed worse than Price by 1.896 bp. Gains from the copied-tail-frozen variant and other package comparisons also remained inconclusive. We plot each task in a separate panel in Figure 3. [event-distribution-full-refit-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/event-distribution-full-refit-v1/summary.md); [event-distribution-frozen-tail-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/event-distribution-frozen-tail-v1/summary.md).

Figure 3 files: [SVG](figures/03-comparisons.svg) | [PNG](figures/03-comparisons.png)

Figure 3. Architecture comparisons by task; lower MAE is better. A: screened news R3, four OHLC channels and 140 steps, 2,236 test events. B: daily-yield pilot, 12 reused validation statements, seed-averaged ungated readers. C: full-refit joint early fusion, 149 reused Fed development documents, 20/30-minute Close-return MAE. Compare values within each panel because the tasks and scales differ. See linked result packs for paired uncertainty.

### 5.3 Final residual recipe: fitting and later selection

During 800 updates of the final text head, native fitting MAE fell from 27.129 to 2.568 bp. On the 56 later-selection documents, MAE rose from 13.652 to 16.907 bp. We also verified that the branch could learn a controlled synthetic signal. Figure 4 shows all 21 recorded fitting and selection checkpoints, including the starting point. Each evaluated learned correction had higher selection error than that starting point, so we selected pass zero for both text and metadata. The recorded trajectories demonstrate successful optimization on fitting events and failure to improve later selection forecasts. They leave the content of the fitted real-data representation unresolved. [Native aggregate](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/volatility-semantic-innovation-v1/native-aggregate.json).

The 13.652 bp starting error in Figure 4 belongs to the 56-document checkpoint-selection cohort. The 18.118385 bp LocalPrice result below belongs to the separate 142-document development cohort after the price refit. They measure different events with different fitted price checkpoints and should be interpreted within their respective comparisons.

Figure 4 files: [SVG](figures/04-fit-and-selection.svg) | [PNG](figures/04-fit-and-selection.png)

Figure 4. Text-head fitting and selection MAE at 21 recorded checkpoints, every ten training passes including pass zero. Blue: 114 fitting documents before 2018. Orange: 56 later selection documents within the original training period. Lines join recorded values without smoothing. The diamond marks the selected initial checkpoint, whose text correction is zero. Different initial cohort errors complicate a causal explanation of the gap.

| Frozen forecast | 142-document development MAE (bp) | 8-date 2026 MAE (bp) |
| --- | --- | --- |
| Persistence / no change | 18.525132 | 9.235015 |
| GlobalPrice | 18.513250 | 9.038276 |
| LocalPrice, prespecified final price path | 18.118385 | 9.421733 |
| LocalPrice + selected metadata | 18.118385 | 9.421733 |
| LocalPrice + selected metadata + text | 18.118385 | 9.421733 |

On the 142-document later-development cohort, LocalPrice improved over Persistence by 0.406747 bp (2.20%). The five-date interval was [−0.047836, 1.020101] bp and the ten-date interval [−0.044464, 0.917505]. Both span zero, leaving the price advantage unresolved. With zero selected corrections, Metadata and Text give exactly the same predictions as LocalPrice. Their gains and paired intervals are therefore exactly zero by construction. These rows report the outcome of checkpoint selection. The attempted text learning is evaluated in Figure 4 and the earlier matched comparisons; the identical final rows add no independent evidence about language's predictive information. [volatility-semantic-innovation-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/volatility-semantic-innovation-v1/summary.md).

LocalPrice's all-six mean pinball score was better than GlobalPrice's by 0.429 bp. Against the initial local-scale interval, however, the gain was about −0.001 bp with intervals spanning zero. Its nominal 80% interval covered 69.1% of all-six outcomes. The incremental value of the learned width head over fixed local scaling therefore remains unresolved.

### 5.4 New-period check

We froze candidates, inputs and scoring rules before opening numeric outcomes for eight 2026 release dates. We used these dates solely for evaluation. LocalPrice scored 9.421733 bp versus 9.235015 for Persistence, a gain of −0.186718 bp. The contrast remained unfavorable in all eight leave-one-date-out averages. Its exploratory five-date BASIC interval, [−0.530772, 0.157335], includes zero. The earlier LocalPrice point advantage reversed in this small sample, with substantial uncertainty about effect size. We also report GlobalPrice's lower observed MAE. Selecting it after viewing these outcomes would require a new independent evaluation. [fed-spx-conditional-forward-2026-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-spx-conditional-forward-2026-v1/summary.md).

Figure 5 files: [SVG](figures/05-price-transfer.svg) | [PNG](figures/05-price-transfer.png)

Figure 5. Paired Persistence-minus-LocalPrice MAE; positive values favor LocalPrice. Left: 142 exposed development documents (119 dates), with a five-date percentile interval. Right: eight conditional new-period dates, with a five-date BASIC interval. Both intervals include zero. We show each procedure separately. The ten-date confirmation interval requires more than the available eight dates.

A separate frozen full-text-plus-metadata Ridge reference, using no price input, scored 9.101306 bp against 9.674087 for its metadata partner. The favorable point contrast was 0.572782 bp, with an exploratory interval of [−0.305006, 1.450569]. This comparison suggests a possible benefit from text that needs confirmation. It concerns a separate Ridge reference; our selected fusion system retained zero text correction. Historical text-version uncertainty and the eight-date sample also limit the comparison.

## 6. Diagnostics and discussion

### 6.1 Possible explanations for the transfer gap

Several explanations remain plausible for the gap between fitting and later selection. The semantic head may fit document-specific or period-specific patterns. The event sample may be too small, the conditional language signal may be weak, or residual distributions may differ between cohorts. Our experiments leave these explanations unresolved. In particular, we generated residual targets using a frozen price reference whose fitting or selection included some text-fitting dates. Forward-chained cross-fitting would give the text stage out-of-sample price residuals. Freezing alone keeps the price parameters fixed during text training. We also observed higher initial fitting MAE than selection MAE, which complicates an explanation based on uniformly small fitting residuals.

Temporal drift is another possible explanation. We compare earlier fitting events with later selection events within the original training period. The 2019–2021 development set and 2026 check are separate cohorts. Evaluating rolling or recency-weighted versions of the final neural text stage would help assess drift, including any effect of the 2022–2024 tightening period. Those experiments remain future work. Likewise, our input includes the first five-minute reaction bar. Testing whether that bar absorbs the useful announcement signal requires varying entry time while holding the target interval fixed.

The final semantic stage uses price states as queries, so its output depends on prices even with a frozen price backbone. Freezing may still limit useful adaptation. In earlier copied-tail studies, we compared trainable and frozen variants without finding reliable text gains. Those studies use a different architecture and reused development data. Isolating freezing's effect in the final exact-null design requires a matched ablation.

### 6.2 Capacity, representation and source coverage

We also evaluated simpler text alternatives. On a common 128-document out-of-fold comparison from the paragraph-eligible training cohort, strongly regularized PriceMetadata scored 15.5021 bp, continuous full-text Ridge 17.1661 and full-paragraph Ridge 16.8767. For all four representation arms, we selected the largest tested penalty, 10,000, on the displayed folds (Figure 6). Full paragraphs improved the pooled text score, while PriceMetadata had the lowest error. These development scores are subject to selection bias. Changing paragraph boundaries also changes representation and coverage, leaving the effect of parameter capacity unresolved. [fed-qwen-paragraph-comparison-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-qwen-paragraph-comparison-v1/summary.md).

After correcting Qwen's model-default input framing, the statement-difference reference improved over PriceMetadata by 0.003694 bp on 149 exposed development documents, with intervals spanning zero. A change in statement wording can accompany a fully anticipated rate decision, so measuring surprise also requires market expectations. Pre-release futures-based surprise features and LLM-scored scalar hawkish/dovish shifts remain untested in this study. [fed-qwen-development-framing-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-qwen-development-framing-v1/summary.md).

We restored omitted economic-projection text in 16 training and four development documents through an append-only update. After the repair, the text head fit its training examples, but we again selected zero correction. The 142 development forecasts therefore remained unchanged. In a separate structure audit, we recovered omitted lists and tables in reviewed documents. These repairs improve content fidelity. Verification of historical release-time versions still requires archival evidence beyond agreement with current HTML and PDF sources. [fed-sep-text-restoration-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-sep-text-restoration-v1/summary.md); [Source-structure evidence](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/fed-text-corpus-scope-v1/source-structure-supplement.md).

### 6.3 Why matched references matter

Populations and metrics matter when comparing architectures. DLinear's historical 58.87% peak validation direction score came from continuous windows; GS-Fuse's 54.8% was an event-test score. A direct ranking would require matched evaluation. Our Chronos-Bolt-tiny check covers one fixed Close-only pretrained package on exposed periods. Both 35- and 512-observation contexts trailed simple references in the three tested periods. Differences in input content, training history and pretraining vintage limit comparisons with other candidates. [pretrained-price-reference-v1](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/results/pretrained-price-reference-v1/summary.md).

We use matched article substitution to measure how a fitted predictor responds to the supplied article. Retraining without text measures a different effect. Historical synthetic counterfactuals were part of the training objectives; for the shuffle diagnostic, we substitute other real documents at inference. Establishing whether the counterfactual-invariance loss reduced content sensitivity would require an isolated ablation. We interpret gate weights, embedding similarity and selected zero residuals alongside matched forecasting errors. Economic causal claims would require additional identification assumptions.

### 6.4 Limitations and next experiments

Our main limitations are scarce independent event dates, repeated development use, uncertain historical text versions, inferred bar semantics and pretrained-encoder vintage. The screened news task, daily Treasury pilot and final Fed experiment differ in population, target and horizon. Most architecture comparisons use few seeds or evaluate several components together. For the eight-date check, we froze the evaluation choices before viewing outcomes, but the small sample and source assumptions limit confirmation. Trading profitability, production latency, large-move subgroup performance and sector-specific predictive value remain outside the completed evaluation.

The next experiment should use forward-chained, cross-fitted residuals, purged price support and a frozen final period. This would help test whether differences in residual distributions explain part of the text-stage transfer gap. Additional independent events with verified release-time text and pre-release expectations would support a broader evaluation. A fixed-target comparison at release time and five minutes later would address the entry-time question, including text-acquisition and inference latency. Earnings, other central banks and sector returns are possible extensions. Each requires prespecified comparisons that account for domain differences, correlated outcomes and additional model selection.

## 7. Conclusion

Across the tested recipes, gains from text remained inconclusive. Our reproduced benchmark initially combined apparent improvements with shared train–test price histories and uncertain article timing. After rebuilding the comparisons, we found little sensitivity to article identity in screened R3 and no reliable benefit from the tested richer fusion mechanisms. In the final staged design, the text head fit earlier events but every evaluated learned correction performed worse than its starting point on later selection events. We selected zero correction, and the resulting price forecast's small reused-development advantage reversed in the conditional 2026 check. The practical lesson is to evaluate a text-dependent contribution explicitly, alongside strong matched references and a documented information cutoff. Establishing a forecasting benefit will require independent confirmation.

## Author contributions and AI use

Yuening Lyu (Nicole) led the post-midterm formulation, timing/window audits, controlled evaluation integration, extensive price/text diagnostics, final staged methodology and evidence synthesis. She also executed and reported shared experiments. Adaeze Ilodianya contributed baseline reproduction and training, DLinear and independent GS-Fuse work, R0–R3 design/protocols, matched evaluation components and final narrative/video integration. Ziyun Chen (Jessica) contributed literature/background, Q-Former padding/attention work, unfreezing checks and official Fed release/market-time integration. Zhaohan Liu (Joye) contributed the 1B reproduction, MoE/Q-Former implementations, caching/tracking and architecture/interpretability work. Each author must confirm this account, including the attribution of shared ideas. [Agreed author order](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/docs/TEAM_AUTHORS.md); [Attribution record](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/blob/e898d5f1a63ec9cee98415e57e3eaabc084a73c9/report/final/meeting-brief/history-review.md).

We used AI assistance for code development, debugging, experiment organization, analysis and drafting. Our verification procedures included executable checks, fixed inputs, source/shape checks, checkpoint-provenance checks and comparison of figures with saved metrics. Documented corrections include the Q-Former padding mask and Qwen input framing. Their forecasting effects are assessed separately in the results. This first-pass manuscript and its figures were prepared with AI assistance using existing source records and aggregates. Before submission, each author must confirm their specific uses, verification steps and final interpretation.

## References

[1] [Y. Zhang, E. Chun, Z. Mao, Y. Wu, and J. Wang. GS-Fuse: Granger-supervised gated fusion and multi-granularity alignment for event-driven financial forecasting. KDD, 2026, pp. 6570–6581.](https://doi.org/10.1145/3770855.3817927)

[2] [Y. Zhang, W. Yang, J. Wang, Q. Ma, and J. Xiong. CAMEF: Causal-augmented multi-modality event-driven financial forecasting by integrating time series patterns and salient macroeconomic announcements. KDD, 2025.](https://doi.org/10.1145/3711896.3736872)

[3] [M. Goswami et al. MOMENT: A family of open time-series foundation models. ICML, 2024.](https://arxiv.org/abs/2402.03885)

[4] [J. Li, D. Li, S. Savarese, and S. Hoi. BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. ICML, 2023.](https://arxiv.org/abs/2301.12597)

[5] [W. Fedus, B. Zoph, and N. Shazeer. Switch Transformers: Scaling to trillion parameter models with simple and efficient sparsity. JMLR 23(120), 2022.](https://jmlr.org/papers/v23/21-0998.html)

[6] [A. Grattafiori et al. The Llama 3 herd of models. arXiv:2407.21783, 2024.](https://arxiv.org/abs/2407.21783)

[7] [Y. Zhang et al. Qwen3 Embedding: Advancing text embedding and reranking through foundation models. arXiv:2506.05176, 2025.](https://arxiv.org/abs/2506.05176)

[8] [T. Kim, J. Kim, Y. Tae, C. Park, J.-H. Choi, and J. Choo. Reversible instance normalization for accurate time-series forecasting against distribution shift. ICLR, 2022.](https://openreview.net/forum?id=cGDAkQo1C0p)

[9] [Y. Liu, H. Wu, J. Wang, and M. Long. Non-stationary Transformers: Exploring the stationarity in time series forecasting. NeurIPS, 2022.](https://arxiv.org/abs/2205.14415)

[10] [A. Zeng, M. Chen, L. Zhang, and Q. Xu. Are Transformers effective for time series forecasting? AAAI, 2023.](https://arxiv.org/abs/2205.13504)

[11] [A. F. Ansari et al. Chronos: Learning the language of time series. arXiv:2403.07815, 2024.](https://arxiv.org/abs/2403.07815)

[12] [C. W. J. Granger. Investigating causal relations by econometric models and cross-spectral methods. Econometrica 37(3):424–438, 1969.](https://doi.org/10.2307/1912791)

[13] [R. J. Hyndman and A. B. Koehler. Another look at measures of forecast accuracy. International Journal of Forecasting 22(4):679–688, 2006.](https://doi.org/10.1016/j.ijforecast.2006.03.001)

[14] [Board of Governors of the Federal Reserve System. Federal Open Market Committee calendars, statements and minutes. Official release source; accessed December 2026.](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)

Code and reproducibility: [Team 23 repository](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting), evidence snapshot e898d5f1a63ec9cee98415e57e3eaabc084a73c9. Dataset lineage, eligibility and information-clock limitations are specified in Section 3 and the linked source-audit records. Code/metrics links embedded throughout this first pass should be retained in a reproducibility appendix or supplement after typesetting.

## Appendix A. Additional representation sensitivity

Figure 6 files: [SVG](figures/06-regularization.svg) | [PNG](figures/06-regularization.png)

Figure 6. Ridge regularization on the same 128 out-of-fold training-era documents. We selected the strongest tested penalty for all arms on these displayed folds. Full paragraphs improved the text-only representation comparison, while PriceMetadata had the lowest error. We reused these folds for selection; changing paragraph boundaries also changes representation and coverage.
