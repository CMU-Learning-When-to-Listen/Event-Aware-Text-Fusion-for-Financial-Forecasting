# Research reset: testing incremental language information in intraday returns

**DRAFT — development evidence, with independent forward validation pending.** The substantive volatility-aware price and semantic-innovation design has completed training, full-period refits and matched development scoring. It is not accepted as an effective text predictor. A separate, append-only repair of omitted economic-projection text has also completed frozen development evaluation. This narrative reports the scientific decisions and supporting evidence; the [33-task plan](../../docs/NEXT_PHASE_PLAN.md) retains its original scope and unresolved gates.

## New-period frozen check and final scope

The [conditional forward check](../../results/fed-spx-conditional-forward-2026-v1/summary.md) evaluates eight2026 release dates after freezing models, text inputs and score rules. Text-only reference predictions preceded any new numeric market values; all predictions preceded future-outcome parsing. No fitting or checkpoint selection used these dates. LocalPrice scores9.421733bp versus Persistence9.235015bp, a−0.186718bp contrast; it remains unfavorable under all eight leave-one-date-out averages. The earlier development point gain therefore does not recur on these dates. GlobalPrice scores9.038276bp but is not newly selected from these outcomes.

The separately frozen no-price corrected full-text-plus-metadata Ridge scores9.101306bp versus9.674087bp for its metadata partner: a+0.572782bp (5.92%) secondary point gain. Its exploratory5-date BASIC interval is[−0.305006,+1.450569]bp, crossing zero. Both early/late groups and all leave-one-date-out averages are positive, which is a follow-up clue rather than confirmation. Only eight dates exist, so the predeclared10-date interval cannot be evaluated. Current text bytes and source delivery timing remain conditional. Selected fusion Text and Metadata reduce algebraically to LocalPrice; their exact equality cannot test whether text contains information.

The [bounded source audit](../../results/fed-text-corpus-scope-v1/final-scope-review.md) reconciles all320 stored texts and124 flagged documents, retaining unknown historical versions, eight paragraph fallbacks and one unresolved figure excerpt. The [two-case joint-policy diagnostic](../../results/fed-joint-policy-sensitivity-v1/summary.md) completes the finite E05 content checks but cannot isolate numeric/action components, infer economic direction or establish accuracy. These task acceptances do not remove source eligibility or confirmation gaps. The final original ledger is30 bounded acceptances,2 partial strict-confirmation tasks and1 conditionally inapplicable trading branch.

## Latest design: explicit price scale and semantic innovation

The latest package is a substantive architecture and supervision change, rather than another depth sweep. A128-dimensional four-block Transformer learns all six future five-minute returns from35 past OHLC bars, with one shared learned future-token template and temporal positions. The local variant explicitly conditions on causal past-price volatility. Separate metadata and text residual stages freeze the earlier stages; the text stage reads full paragraph vectors and current/prior/difference features. Quantile-width gradients are prevented from changing the median head. Both price variants complete60 epochs and4,260 updates on the native split, followed by fixed-exposure refits on all205,201 original-training windows.

On the same142 paragraph-eligible, repeatedly exposed development documents, mean20/30-minute MAE is18.118385bp for the local price model and18.525132bp for Persistence. The0.406747bp (2.20%) observed gain has a5-date interval[-0.047836,1.020101] and10-date interval[-0.044464,0.917505]bp. This is a promising point estimate, not a resolved forecasting advantage. Both metadata and text select zero corrective training passes; their forecasts equal local price exactly. Consequently the text comparison rejects this trained recipe as a useful addition, while providing no general proof that language lacks information.

The optimization evidence is stronger than a claim based on update count: the text head completes800 updates and lowers native fitting MAE from27.129032 to2.568013bp, while its final selection MAE rises from13.651970 to16.906805bp. It also learns the controlled synthetic signal. The observed failure is therefore a fitting/temporal-transfer gap in this recipe; neither model capacity nor insufficient update count alone explains it. The local model's interval score beats the globally scaled model, but not its own initial local-scale interval, so a learned uncertainty-prediction gain is not claimed. See the [full result pack](../../results/volatility-semantic-innovation-v1/summary.md) and [training trajectories](../../results/volatility-semantic-innovation-v1/native-aggregate.json).

The [source reconciliation](../../results/fed-text-corpus-scope-v1/evidence-reconciliation.md) separately identifies20 quarterly-minute documents whose economic-projection appendices are largely absent from the curated model input. Their16 original-training and4 later-development additions were evaluated in a fixed append-only comparison. The repaired text model completes800 updates and reduces fit MAE to2.320bp, but still selects zero correction; its142 later forecasts equal the body-only model and metadata reference exactly. See the [paired restoration result](../../results/fed-sep-text-restoration-v1/summary.md). Current publisher HTML agrees with the stored PDF prose, but does not certify historical web availability; images and table-cell relationships remain incompletely represented. Fixing this real input defect is distinct from claiming it caused the forecasting failure.

The subsequent [structured-content audit](../../results/fed-text-corpus-scope-v1/source-structure-supplement.md) identifies a concrete extraction mechanism: the earlier HTML helper selects paragraphs only, and its one-way PDF check cannot detect omitted lists or tables. Three reviewed lists and two tables are absent from model text. A new explicitly invoked extractor preserves headings, nested item identity and table cells, and recovers all eight reviewed list items and both tables in real-input checks. Existing frozen experiments are preserved. Only one of these verified affected documents lies in the native fit split, and that omission is a small currency-arrangement table; the findings do not by themselves justify another full training campaign or explain the prior prediction failure.

## Question and falsifiable explanation

Can release-available Federal Reserve text improve short-horizon signed SPX return forecasts beyond price history and known event metadata? A testable explanation for weak apparent text effects is that information-clock errors, limited event supervision, or the training recipe prevent a reader from extracting incremental information. This explanation predicts that, after fixing the clock and holding the price reference and evaluation cohort fixed, an adequately trained text reader will outperform its metadata and price counterparts and respond to a past-only language intervention. Failure under a sufficiently powered, frozen protocol would count against that explanation for the tested setting; a single failed adapter does not settle it. The contribution sought is a controlled evaluation of this question, not a claim of state-of-the-art performance.

## Information clock, sample and recipe

The timestamp-only [clock audit](../../results/research-reset-audit-v1/clock-audit.json) found 3,583 calendar-illegal retained bars and 172 expected legal bars missing in the older grid (`retained_illegal_bar_count`, `session_gaps.calendar_expected_legal_bars_missing`). The five-minute bar-start convention is inferred, not vendor-confirmed. The strict-calendar cohorts reject illegal or discontinuous support and preserve actual time offsets across sessions. `SPX-PX6-CAL-GRID5-DEC-v1` observes 35 bars through the decision Close; `SPX-PX6-CAL-GRID5-EMB-v1` ends its history one bar earlier, with matched anchors and targets. Both predict six subsequent cumulative log returns in basis points. Thus a clock comparison is meaningful within the matched design; older CNN or Fed price histories are not interchangeable with these inputs.

For `FED-PX6TX-ALL-CAL-REL5-EMB-v1`, direct references use 171 training and 149 validation documents, but only 165 and 125 distinct dates respectively. Text coverage varies considerably, and the earlier 2,048-token encoded-length cap was reached by 62 training and 70 validation documents; reaching the cap does not prove truncation. See [text coverage](../../results/research-reset-audit-v1/text-coverage.json), `splits` and `previous_encoder_cap`. Release timing and encoder vintage remain limitations. The direct Ridge fits use squared-error training and strong regularization selected at the upper grid boundary, while evaluation uses MAE; that recipe is a limited reference rather than an exhaustive test of language representations.

## Controlled diagnostics

The paired clock experiment trains `none+Transformer128x4~none~none` with identical anchors, targets and support masks. Fit/select/score contain 144,244/36,032/24,855 windows; the score era, 2018–May 2019, was previously used in project development. Mean six-horizon MAE is window-weighted, in bp. Paired gains below equal reference MAE minus DEC MAE; positive favors DEC.

| Comparison on matched score windows | Mean MAE or paired gain (bp) |
|---|---:|
| DEC | 10.435477 |
| EMB | 10.435110 |
| DEC gain over EMB; 10-date-block 95% interval | −0.000367 [−0.011832, 0.010980] |
| DEC gain over fit-only `TrainMedian`; same interval | 0.004312 [−0.009158, 0.018350] |

Source: [clock metrics](../../results/calendar-clock-pair-v1/metrics.json), `score`, `baselines`, `comparisons` and `fold_counts`. The clock difference and the comparison with `TrainMedian` are unresolved. A separate [expanding chronology](../../results/calendar-price-expanding-v1/metrics.json), `outer_folds`, finds `none+Ridge~none~none` behind `TrainMedian` in all three periods; fixed augmented-feature `none+GBDT~none~none` is behind in 2014–15 and unresolved in the next two periods. The last period reuses saved forecasts. These development comparisons do not establish a stable price advantage or prove its absence.

For the Fed references below, all rows use the same 149 validation documents and 20/30-minute mean return MAE in bp. All nonconstant rows include metadata and availability; the text rows also include price summaries.

| Fixed reference | Mean MAE (bp) |
|---|---:|
| `TrainMedian` | 18.302051 |
| `none+PriceFeatures~none~Ridge` | 18.338819 |
| `Qwen3-Embedding-0.6B(frozen)+PriceFeatures~TokenWeightedPool~Ridge` | 18.457273 |
| `Qwen3-Embedding-0.6B(frozen)+PriceFeatures~PastChangePool~Ridge` | 18.266538 |

Source: [Fed reference metrics](../../results/fed-price-text-references-v1/metrics.json), `validation` and `paired_gain`. These text references use the historical `raw-content-v1` input policy, which bypasses the pinned tokenizer's default terminal marker. They test that custom encoding protocol rather than a faithful model-default Qwen reference. The [corrected input protocol](../../docs/FED_QWEN_INPUT_POLICY.md) appends the verified marker to each chunk and prefix. The corrected cache and matched 149-document development market-forecast comparison are complete; this reused-development result does not establish a market benefit or independent confirmation.

Under the historical policy, the past-change gain over price plus metadata is 0.072281 bp, with 10-date-block 95% interval [−0.061149, 0.210708]; the full-text contrast is also unresolved. Past-change availability is masked where no strictly earlier same-kind document exists. The donor intervention uses the same fitted full-text head and strictly earlier same-kind donors, so it is a useful sensitivity check, not causal proof. Intervals are exploratory and unadjusted for project-wide selection.

The [joint reader pilot](../../results/fed-joint-reader-pilot-v1/metrics.json), `selected_updates`, selected zero updates for all five residual reader arms after chronological development selection. Their identical validation forecasts and language-intervention predictions follow algebraically from zero residuals; they cannot measure whether text carries information. Fitting error fell in some arms while development error worsened, leaving sample size, temporal shift, optimization and representation suitability unresolved.

The [corrected-framing reader comparison](../../results/fed-qwen-reader-train-v2/summary.md) holds the inherited price checkpoint and reader settings fixed across fresh raw/default training caches. It uses114 early fit and57 later original-training documents, with no original validation files or final refit. All ten arms again select update0 among the checkpoints evaluated every25 updates. Corrected attention fitting MAE falls from27.105307 to10.701605bp, but its final inner-development MAE is18.112904bp versus the13.875482bp frozen-price reference. This identifies a fitting/generalization gap in the tested setup; it neither proves text lacks information nor tests unmeasured intermediate steps.

Separately, on the same strict-calendar price development score period, fixed quantile `none+GBDT~none~none` improves mean .1/.5/.9 pinball loss over `PastRMSQuantiles` by 0.050222 bp (10-date-block interval [0.034988, 0.067187]); see [risk metrics](../../results/calendar-risk-quantiles-v1/metrics.json), `paired_score_raw_pinball`. This price-only distributional diagnostic is not signed-return MAE or evidence for text value.

## Corrected framing and content coverage

The [matched corrected-framing development comparison](../../results/fed-qwen-development-framing-v1/summary.md) uses the same 149 previously exposed documents and frozen Qwen snapshot across input policies. On equal-instant-weighted mean 20/30-minute MAE, model-default Delta scores **18.335125 bp** versus **18.338819 bp** for PriceMetadata. The gain is **0.003694 bp**, with exploratory 5-date and 10-date 95% percentile intervals of **[−0.334877, 0.312349]** and **[−0.313620, 0.279395] bp**, respectively. Both cross zero; reused outcomes, timing, encoder vintage, fixed linear heads and multiplicity limit inference. The corrected comparison does not establish a predictive improvement.

The [corrected prefix/full training-fold comparison](../../results/fed-qwen-truncation-train-v1/summary.md) selects pooled MAEs of **17.388167 bp** for the first 2,048 Qwen content tokens, **17.240173 bp** for full chunked content, and **15.630001 bp** for PriceMetadata. The same three support-purged original-training folds both selected and evaluated the recipes, with 129 out-of-fold documents; the folds are exposed development. Full content also changes chunking and pooling, so the difference is a package comparison, not an isolated truncation effect.

On the later matched 170-document paragraph cohort, the [post-result single-pass First2048 supplement](../../results/fed-qwen-paragraph-prefix-supplement-v1/summary.md) scores **17.312674 bp**, versus **16.876695 bp** for full paragraphs and **15.502094 bp** for PriceMetadata on the same 128 out-of-fold events. The additional arm was specified after the original four outcomes; these scores again reuse selection folds. A separate [114-fit/56-selection literal-paragraph reader](../../results/fed-paragraph-reader-train-v1/summary.md) selects zero for both text readers and metadata controls.

The later [three-arm paragraph event experiment](../../results/event-distribution-paragraph-train-v1/summary.md) retains the original joint foundation and dense replay, but uses the 114/56 paragraph cohort. TextStd32 selects zero and its primary gain versus Metadata is **−0.028369 bp**, with 5/10-date intervals crossing zero; TextNative versus Metadata gain is **−0.000098 bp**, also unresolved. At initialization semantic-to-structural token RMS is .798% at native scale and 25.52% at scale 32; both scales fit a synthetic signal. Those functional observations do not identify the cause of the real-data result. The selected TextStd32 and Price forecasts are equal by construction, not proof that text lacks information. Secondary pinball comparisons do not replace the failed primary MAE finding.

## Integrated distribution-aware event forecasting

The [event-distribution-fusion-v1 design](../../experiments/event-distribution-fusion-v1/README.md) combines a `none+DistributionTransformer128x4~none~OrderedQuantiles` price foundation with `Qwen3-Embedding-0.6B(frozen)+DistributionTransformer128x4(frozen)~EventTokenTail2~BoundedResidualQuantiles` event adaptation. The 128-dimensional, four-block foundation maps 35 OHLC bars and a single learned future token repeated at six time positions to median returns and ordered lower/upper quantiles. Event tokens enter a trainable copy of the final two blocks through a rank-16 projection; a bounded residual is anchored to an immutable price foundation, with dense price replay during event training. The separately trained Metadata arm zeros semantic channels while preserving document slots, masks, ages and availability. `[aux=joint]` allows outer-quantile gradients into the shared price representation; `[aux=detached]` limits them to the width head. This is a package comparison, not an isolated test of any one architectural ingredient.

The two price foundations were fit on 144,244 pre-2016 windows and selected on 36,032 windows in 2016–2017; they were not refit on the full original-training price population. Each of four event arms was refit on all 171 `FED-PX6TX-ALL-CAL-REL5-DEC-train-v1` documents using durations selected on the 114/57 internal chronology, then frozen and scored on 149 previously exposed `FED-PX6TX-ALL-CAL-REL5-DEC-dev-v1` documents (125 dates, 139 release instants). The paired 20/30-minute median MAE in bp is:

| Foundation and event input | MAE (bp) |
|---|---:|
| `[aux=joint]` price foundation | 18.493 |
| `[aux=joint]` Metadata | 19.384 |
| `[aux=joint]` Text | 19.643 |
| `[aux=detached]` price foundation | 18.341 |
| `[aux=detached]` Metadata | 21.523 |
| `[aux=detached]` Text | 22.045 |

The prespecified primary joint Text-versus-Metadata gain is **−0.258496 bp** (positive favors Text), with exploratory 5-date 95% interval **[−0.738910, 0.320438] bp** and 10-date interval **[−0.733024, 0.225542] bp**. The primary comparison therefore failed to establish a text advantage. Intervals are 2,000 circular date-block percentile resamples without multiplicity correction, not independent confirmation. The joint-versus-detached event-arm difference compares whole foundations and does not establish a text mechanism; selected pass budgets also differ across some arms. The joint Text nominal 80% interval covers 80.3% of targets, but its six-horizon pinball loss of 5.139 bp exceeds joint Price's 5.083 bp. Coverage alone is not a risk-forecast success. [Final metrics and provenance](../../results/event-distribution-fusion-v1/summary.md).

## Full-training pipeline and repeated-development sensitivity

The [full-refit result](../../results/event-distribution-full-refit-v1/summary.md) completes the all-training refit previously missing from the early-foundation comparison. Its raw price population contains **205,201** calendar-valid training windows; the three earlier purged folds contain 205,131, with 70 extra windows across their internal boundaries (35 at each of the 2016 and 2018 boundaries). New joint and detached price foundations start from scratch and complete the previously fixed **9 and 19 full passes** on all permitted price windows. Four freshly initialized event modules then complete **20/20/30/40 passes** on all 171 training documents. Input, target and metadata scaling are refit on permitted training data. All six paths and predictions are frozen before the same 149 previously exposed documents are scored. This is a repeated-development sensitivity, not independent confirmation.

| Full-training foundation and event input | 20/30-minute MAE (bp) |
|---|---:|
| Joint Price | 18.295773 |
| Joint Metadata | 20.358044 |
| Joint Text | 20.191992 |
| Detached Price | 18.212007 |
| Detached Metadata | 21.446696 |
| Detached Text | 22.073173 |

The prespecified joint Text-versus-Metadata gain is **+0.166052 bp**, with exploratory 5-date 95% interval **[−0.287721, 0.544518] bp** and 10-date interval **[−0.195945, 0.543360] bp**. Both include zero. Joint Text also has higher error than its frozen price foundation. Persistence, full-price-training median and event-training weighted median score **18.319422**, **18.297646** and **18.302051 bp**, respectively. Both price foundations' comparisons against all three constants have 5- and 10-date intervals crossing zero; these comparisons do not establish a reliable price advantage. Intervals are exploratory 2,000-draw circular date-block percentile intervals without multiple-comparison adjustment.

The earlier [fixed-early-foundation result](../../results/event-distribution-fusion-v1/summary.md) remains a separate completed comparison. A target-free fixed-weight probe of those earlier Text arms found forecast responses to content interventions, which does not establish improved accuracy. The full-refit package changes price-training coverage, normalization and replay population together; it cannot attribute any difference to training-set size or one architecture component. Selected pass budgets differ across arms. Historical release-time text, supplier clock and encoder vintage remain uncertain, and no independent confirmation or profitability claim follows.

## Fixed price-optimization comparison

The completed [fresh-input comparison](../../results/calendar-optimization-colab-v1/analysis.md) tests seven predeclared batch/rate/loss recipes on one L4. All use the same 144,244 fit and 36,032 selection windows and a newly trained `none+Transformer128x4~none~none` reference. The full-batch arms stopped after 24/29 updates, batch8,192 after324/342, and batch2,048 after1,065/1,349. All stopped under the same selection-patience rule, so exposure differs; this is not a pure batch-size effect.

The aligned-MAE recipe was selected before the previously exposed 24,855-window score period was opened. Its comparison is:

| Frozen forecast | Development MAE (bp) |
|---|---:|
| Selected aligned-MAE Transformer | 10.433961 |
| Fresh SmoothL1 Transformer reference | 10.435478 |
| Fit-only TrainMedian | 10.439788 |
| Persistence | 10.449489 |

The selected recipe improves over the fresh reference by0.001517bp and over TrainMedian by0.005828bp (0.0558%). These are small descriptive differences, with no paired uncertainty interval or independent confirmation. They do not establish useful forecasting advantage. The [complete curves and diagnostics](../../results/calendar-optimization-colab-v1/metrics.json) show finite logged losses and gradients. Training error continued to fall after the selected epoch in minibatch arms while selection error increased; the high-rate full-batch arm was clipped in21 of24 updates. Stopping occurred with rates still60%-89% of their observed peaks, so this screen cannot certify convergence or behavior after a large learning-rate reduction. It does show that simply increasing update counts did not produce a material development improvement in these fixed recipes.

Further batch/depth expansion is not prioritized from this result. The [matched training-text framing check](../../results/fed-qwen-framing-train-h200-v2/summary.md) is now complete with identical Qwen weights, text membership, chunking, batching and hardware. All171 training documents and579 chunks match. Default framing raises prefix category accuracy from77.6% to81.6%, but full-content macro F1 falls from62.99% to59.95%; this mixed category evidence is not a forecasting result. Source-version and independent-confirmation limitations remain.

## Completing the original optimization schedule

The [matched late-rate diagnostic](../../results/calendar-lr-continuation-v1/summary.md)
forked the same epoch15 state into two ten-epoch continuations. The original cosine
schedule had lower fit/select MAE than an immediate fixed3e-5 rate at epoch25.
Because it was still improving, that exact cosine trajectory then completed its
originally specified60 epochs, with no new hyperparameter candidate or score access.

| Same cosine trajectory | Fit MAE (bp) | 2016–2017 selection MAE (bp) |
|---|---:|---:|
| Selected epoch25 | 12.445185 | 6.609677 |
| Final epoch60 | 11.659571 | 6.676368 |
| Fixed training-median reference | 12.591160 | 6.626303 |

The [verified continuation](../../results/calendar-full-schedule-v1/summary.md)
contains4,260 total updates; its selected weights remain exactly those of epoch25.
Fit MAE continues falling, including0.101052bp over the final ten epochs, so global
optimization convergence is not certified. Nevertheless, additional training along
this trajectory did not improve selection performance. This distinguishes ongoing
fitting from transferable improvement. Absolute fit/select error levels refer to
different market periods and should not themselves be interpreted as an overfitting
gap. No independent outcomes were opened. The subsequent reader comparison uses a new
DEC event cache matched to these selected weights; historical EMB hidden states are
not interchangeable.

The [selected-DEC reader experiment](../../results/fed-dec-reader-train-v1/summary.md)
retains the same114/57-document inner chronology and20/30-minute targets. A4,161-parameter
price calibration head selects125 updates and achieves13.823500bp, versus13.886058bp
for the frozen price reference and13.910106bp for Persistence. The exploratory10-date-block
gain interval versus Persistence is[−0.780685,1.342657]bp, so the small improvement is unresolved.
Both MLP and attention text heads, and their matched metadata partners, select update0.
Attention-text fitting MAE falls from27.036386 to9.616457bp by250 updates, but that final
checkpoint's inner-development MAE is17.815105bp. The selected text and metadata forecasts
are identical; their zero gain interval is algebraic identity, not evidence that text
information has been excluded precisely. No original validation or test was opened.

## CPU objective and lexical checks

The [fit-only loss-influence diagnostic](../../results/price-loss-influence-v1/summary.md)
evaluates both losses at the same selected weights. The largest-return1% of all144,244
fit windows contribute2.38% of summed individual readout-gradient norms under SmoothL1
and1.30% under aligned MAE. A separate1,024-window full-network sample shows the same
relative weighting direction. Norm sums ignore cancellation and optimizer state; this
does not establish causal training dominance, convergence or forecast improvement.

Two additional diagnostics reuse the three support-purged chronological training folds,
not the 149-document validation cohort. The fixed alpha grid is 1/100/10000; each recipe
selects alpha10000 using these same folds. Pooled mean20/30-minute MAEs below therefore
include development selection and are not independent performance estimates.

| Training-fold reference | Pooled MAE (bp) |
|---|---:|
| Price + metadata, squared-loss Ridge | 15.630001 |
| Price + metadata + TF-IDF, squared-loss Ridge | 16.713815 |
| Price + metadata, MAE + L2 | 15.9302 |
| Price + metadata + full text, MAE + L2 | 17.0139 |
| Price + metadata + text change, MAE + L2 | 16.0496 |

Sources: [lexical metrics](../../results/fed-lexical-reference-v1/metrics.json) and
[convex metrics](../../results/fed-convex-mae-reference-v1/metrics.json). The lexical
reference fits vocabulary only on each fold's fit documents. Its simple token pattern
cannot preserve negative signs and decimal numbers as complete numerical values.
The MAE+L2 dual QP has an unpenalized intercept and fit-only target scaling; all72
horizon-level solves pass independent primal/dual feasibility and gap checks, with
maximum gap2.82e-10 in normalized objective units. Matched Ridge fold metrics reproduce
exactly. Neither fixed recipe rescues the training-period text comparison. This removes
insufficient numerical optimization as an explanation for these penalized linear fits;
it does not clear neural training, establish a pure loss-function effect, or evaluate
corrected model-default Qwen embeddings. All source timing and sample limitations remain.

## Evidence, scope and confirmation

A separate [numeric-content diagnostic](../../results/fed-numeric-content-probe-v1/summary.md)
extracts explicit policy targets from71 training statements, using60 earlier statements to
fit fixed linear probes and11 later statements for a small extrapolation check. Raw/default
Qwen probes have0.661/1.078 percentage-point target-bound MAE, versus0.091 for the previous
public parsed target. Ten later ranges were unseen in fit, so this does not establish absent
encoded information or return predictability.

The [direct parsed-policy return comparison](../../results/fed-parsed-policy-return-v1/summary.md)
bypasses those embeddings for current targets, actions and previous-parseable-target changes.
Both arms retain the same price queries, metadata and extraction masks. Earlier data select
the strongest fixed penalty for both; all16 convex fits pass numerical certificates. On57
later original-training events, adding the fields gives14.063282bp versus14.050743bp for the
matched control (gain−0.012540bp; exploratory10-date interval[−0.029129,0.002994]). This limits
an embedding-only explanation for failure of these particular policy fields, while leaving
other language content, information clocks and generalization questions open.

Two subsequent CPU price checks test specific remaining explanations without
expanding depth search. A [matched multiscale Ridge package](../../results/calendar-multiscale-reference-v1/summary.md)
adds nine1/5/20-session features while recomputing both arms on full20-session
support. Gains over the35-bar feature reference are +0.01242/+0.00456/−0.00240bp
across the three exposed periods; both arms trail the fit-only median. A
[pinned Chronos-Bolt tiny reference](../../results/pretrained-price-reference-v1/summary.md)
uses35/512 Close contexts on94,760 shared512-support windows. Longer context
improves this checkpoint, but both variants trail Persistence, TrainMedian and
Ridge. Input information differs and pretrained financial-history contamination
is unresolved; this cannot identify a causal benefit or failure of pretraining.

The [corrected quote-source probe](../../results/taq-quote-source-probe-v2/summary.md)
checks one five-minute SPY development extract, not a new forecasting dataset or
NBBO reconstruction. The [recent FOMC source audit](../../results/fed-recent-source-audit-v1/summary.md)
verifies official release dates/times for31 statements/minutes,24 strictly after
the encoding-artifact-date scenario. Price-window coverage and release-day text
version identity remain unverified. Neither the ETF source probe nor these
metadata counts clear independent confirmation. The [selection/refit contract](../../docs/FINAL_MODEL_SELECTION_CONTRACT.md)
requires locking price and reader choices before final refitting and forbids
price-pretraining labels from entering the reader-development period.

| Claim | Evidence | Scope / remaining gap |
|---|---|---|
| Latest-bar clock advantage is unresolved | Matched clock comparison above | One training run per arm; exposed development era; bar convention inferred. |
| Incremental language MAE benefit is unestablished | Matched corrected-framing Ridge, zero-update reader pilot, and integrated four-arm comparison | The full-refit primary gain is +0.166052 bp with both date-block intervals crossing zero; all results are exposed development, not an independent test. |
| Reserved Fed period is not an independent price holdout | [Exposure audit](../../results/research-reset-audit-v1/holdout-exposure.json), `exact_timestamp_support_audit` | 166 of 172 reserved documents reuse at least one direct Close-label bar in previously scored C1 price support; four metadata-nonoverlap candidates are not a powered confirmation set. |
| Integrated event-token package did not establish a primary text gain | [Full refit](../../results/event-distribution-full-refit-v1/summary.md); [early foundations](../../results/event-distribution-fusion-v1/summary.md) | Both four-arm comparisons and reused-development scores are complete; their different input coverage and budgets limit attribution. Independent confirmation remains open. |
| Input framing or truncated coverage alone explains weak text gains | [Paired framing](../../results/fed-qwen-development-framing-v1/summary.md); [prefix/full package](../../results/fed-qwen-truncation-train-v1/summary.md) | Corrected Delta gain is unresolved; prefix/full changes content and pooling together and both trail PriceMetadata on the selected training folds. |
| Risk coverage or a joint/detached package difference proves text success | [Four-arm result](../../results/event-distribution-fusion-v1/summary.md) | Coverage is not a proper standalone risk comparison; differing foundations and selected budgets prevent a single-component causal claim. |

## Engineering changes and evidence boundaries

The following matrix connects each intervention to the observable comparison and the explanation it can and cannot support. The metric and population differ across rows; scores must not be ranked across rows.

| Trigger and intervention | Comparable evidence and observed effect | What the evidence cannot establish |
|---|---|---|
| **Calendar and information clock.** Illegal/discontinuous bars and an ambiguous latest-bar convention prompted strict-calendar support and matched DEC/EMB clocks. | On the same exposed price-development anchors, DEC minus EMB gain is −0.000367 bp; both date-block intervals cross zero. [Clock comparison](../../results/calendar-clock-pair-v1/summary.md); [timestamp audit](../../results/research-reset-audit-v1/clock-audit.json). | The supplier's timezone and bar-start convention remain inferred. DEC/EMB differ in input normalization as well as history; one run per arm does not establish no clock effect or repair historical text availability. |
| **Original optimization schedule.** Continued fitting after the selected price checkpoint prompted completion of the fixed 60-epoch trajectory. | Fit MAE declines from 12.445185 to 11.659571 bp from epoch 25 to 60; selection MAE changes from 6.609677 to 6.676368 bp, so the selected checkpoint remains epoch 25. [Full schedule](../../results/calendar-full-schedule-v1/summary.md). | Fit and selection are different periods. A complete schedule does not certify global convergence or all possible recipes, and the changes do not isolate a causal generalization gap from the raw levels. |
| **Batch, rate and loss.** Uncertain optimization prompted seven fixed recipes including aligned MAE and SmoothL1. | Selected aligned MAE scores 10.433961 bp versus 10.435478 for a fresh SmoothL1 Transformer and 10.439788 for TrainMedian on exposed price development. [Fixed-input comparison](../../results/calendar-optimization-colab-v1/summary.md). | Candidates had different stopping/exposure and no new paired interval; this is not a pure batch-size or loss effect, or proof of useful price advantage. |
| **Qwen input framing.** The historical path omitted the tokenizer's default terminal marker, prompting matched raw/default encodings. | On 149 reused development documents, corrected default Delta scores 18.335125 bp versus 18.338819 for PriceMetadata; its 10-date gain interval [−0.313620, 0.279395] bp crosses zero. [Paired framing](../../results/fed-qwen-development-framing-v1/summary.md). | The matched representation change does not establish a market benefit; the linear reference, modern encoder vintage, clock and repeatedly exposed outcomes limit inference. |
| **Single-LF paragraphs and prefix.** The earlier blank-line proxy missed builder-normalized boundaries; one unknown PDF fallback was excluded before encoding. | On 170 original-training documents and 128 unique fold events, PriceMetadata/full paragraph/paragraph prefix/single-pass First2048 score 15.5021/16.8767/17.0368/17.3127 bp. [Paragraph comparison](../../results/fed-qwen-paragraph-comparison-v1/summary.md); [single-pass supplement](../../results/fed-qwen-paragraph-prefix-supplement-v1/summary.md). | The single-pass supplement was specified after the original outcomes; selection and scoring reuse folds, while content coverage, tokenization and pooling change together. Results do not isolate paragraph effects, establish text gain or certify original PDF layout. |
| **Paragraph readers and semantic scale.** Zero-correction readers and a small initial semantic component motivated a fixed scale-32 event-token arm. | On114 fit/56 selection events, MLP/attention text heads and metadata partners select zero. At initialization semantic-to-structural token RMS is .798%/25.52% for scales1/32; both scales fit a synthetic signal. On real selection events TextStd32 selects zero; primary gain versus Metadata is −0.028369 bp with 5/10-date intervals crossing zero, and TextNative gain is −0.000098 bp, also unresolved. [Readers](../../results/fed-paragraph-reader-train-v1/summary.md); [scale probe](../../results/event-semantic-scale-preflight-v1/summary.md); [synthetic check](../../results/event-semantic-trainability-v1/summary.md); [three arms](../../results/event-distribution-paragraph-train-v1/summary.md). | Initial RMS and a synthetic fit without dense replay do not establish why the real-data outcome occurred. The same56 events select and evaluate checkpoints, while the synthetic task uses artificial labels; zero TextStd32 versus Price is algebraic, not proof text has no information. |
| **Distribution-aware event tail.** Price-only conditional-risk evidence and zero-update readers motivated event tokens inside copied tail blocks, bounded residuals and dense replay. | With early price foundations, four frozen event-module refits score 149 reused documents; joint Text 19.643 bp versus joint Metadata 19.384 bp, primary gain −0.258496 bp and 5/10-date intervals include zero. [Integrated package](../../results/event-distribution-fusion-v1/summary.md). | Multiple components change together, selected budgets differ, and a joint/detached difference is not an isolated early-fusion or text mechanism. These are development results, not independent confirmation. |
| **All-price-training refit.** The early-foundation comparison had not refit its price stages on every permitted original-training window. | Fresh joint/detached foundations use 205,201 windows for 9/19 fixed passes; four event modules use all 171 documents for 20/20/30/40 passes. On 149 reused documents, joint Text gain versus Metadata is +0.166052 bp with both date-block intervals crossing zero; Text is worse than joint Price. [Full refit](../../results/event-distribution-full-refit-v1/summary.md). | Price-training coverage, input/target scales and replay population change together versus the earlier package. This is repeated-development sensitivity, not a fixed-budget component experiment, fresh test or independent confirmation. |
| **Frozen versus adapted tail.** The copied event tail might account for weak transfer; a fixed-tail counterpart retains the same foundation, inputs and initial tensors. | On the 57-event inner-development set, frozen Text/Metadata score 13.779/13.657 bp versus adapted Text/Metadata 13.621/13.619 bp; the matched frozen/adapted and text/metadata intervals cross zero. [Frozen-tail comparison](../../results/event-distribution-frozen-tail-v1/summary.md). | Stopping was selected on the same events and differs across arms; intervals do not establish tail irrelevance or a fixed-duration causal effect. |
| **Semantic interventions.** The fixed full-refit Text path was tested with zero semantics and a strictly prior matched donor; a separate fit-only probe zeroed or swapped paragraph slots. | On149 exposed documents, real-versus-zero gain is −0.0286 bp; on142 matched rows, real-versus-donor gain is −0.0112 bp, both with block intervals crossing zero. On60 fit documents, policy-paragraph zero changes TextNative's 20/30 predictions by mean absolute .008374 bp. In the13-document subset matched within10% of cached content-token count, policy zero/control zero/swap changes are .008548/.005932/.001819 bp. Metadata and zero-head TextStd32 are exactly invariant. [Full controls](../../results/event-distribution-full-content-controls-v1/summary.md); [fit-only Phase A](../../results/fed-text-semantic-counterfactual-v1/summary.md). | The fit-only outputs measure sensitivity, not market accuracy, semantic correctness or directional forecasting; matched text is not assumed meaningless. Numeric and directional edits remain unexecuted. The149/142 interventions are fixed-weight reused-development sensitivities, not causal market effects. |
| **No-price text/metadata reference.** Corrected full-text-plus-metadata Ridge and its metadata partner use no price inputs. | On149 previously exposed development documents, Metadata/Text-plus-Metadata MAE is18.3138/18.9739 bp; paired gain −0.6602 bp has exploratory5/10-date intervals [−1.2857,−0.0118]/[−1.2513,−0.0465]. [No-price comparison](../../results/fed-text-only-corrected-ridge-v1/summary.md). | Text-plus-metadata is not pure text. The linear references differ from the neural architecture and cannot isolate a price-backbone cause. These outcomes are repeated development; intervals are not multiplicity-adjusted. |
| **Separate risk objective.** Point-MAE results do not settle conditional distribution prediction, so a fixed price-only quantile diagnostic uses pinball loss. | Quantile GBDT scores 3.313953 bp versus 3.364175 for PastRMSQuantiles; the 10-date gain interval is [0.034988, 0.067187] bp on exposed price development. [Risk diagnostic](../../results/calendar-risk-quantiles-v1/summary.md). | This separate price-only proper-score comparison is not evidence of signed-return MAE improvement, text value, independent confirmation or profitable trading. Coverage alone is not risk-forecast success. |

The fixed paragraph comparison completed its bounded protocol on 170 prequalified builder-normalized documents and 128 out-of-fold events. A [post-result supplement](../../results/fed-qwen-paragraph-prefix-supplement-v1/summary.md) subsequently evaluated the existing single-pass First2048 reference on the same fold intersections. The excluded boundary was identified before encoding. This does not certify original PDF paragraphs or complete source scope: stored `model_text` may omit PDF appendices, and historical release-time version and availability questions remain under D01. The separate [literal-paragraph neural reader](../../results/fed-paragraph-reader-train-v1/summary.md) completed on114/56 events and selected zero for both text heads and their metadata partners.

The revised clock and controlled baselines make the original hypothesis more testable, but they do not establish a signed-return MAE advantage from event text. In the full-training refit, the primary joint text gain is small and both date-block intervals cross zero, while joint Text is worse than joint Price. Earlier zero-update readers and fixed-checkpoint text interventions constrain specific explanations without proving text lacks information or identifying a market-causal effect. The 149-document period has been repeatedly examined, historical text timing remains uncertain, and no independent confirmation cohort has been scored.

The [stored-corpus scope audit](../../results/fed-text-corpus-scope-v1/summary.md) covers all 320 historical training/development documents (171/149), with source and model-text fingerprints checked against the existing ledger. Stored source and model text are exactly equal for 148 documents; 133 model texts exceed 2,048 Qwen content tokens. Nonidentical text alone does not establish semantic loss or leakage. The historical ledger contains multiple evidence tiers of different strength, including official records, release-day captures and before-cutoff archives; this pass did not independently reverify archive bytes or newly certify first-publication times. A type-and-release-date join finds zero overlap between these 320 historical rows and the separate 31 recent candidates, so the latter audit's timing or version evidence cannot be transferred to the historical cohort. **D01 remains partial.**

The [current text-version audit](../../results/fed-text-version-information-v1/summary.md) checked 31 current official HTML documents and four partial PDF comparisons. One of 31 sources has a verified same-day archive capture 608 seconds after release; its normalized paragraphs and numeric multiset match the current minutes, but this is not byte equality. No release-time or five-minute version was verified, and the other 30 sources have no verified capture in this audit. Current official HTML remains conditional evidence about release-time wording. Differences in document scope and extraction remain unresolved. The audit excludes neither a useful text signal nor all timing errors; it narrows what can be claimed about the source.

Next, verify the supplier’s bar semantics and investigate archived release-time versions and expectation information. E05 remains partial: fit-only matched-paragraph sensitivity is complete, while numeric and directional edits remain unexecuted; there is no forecasting result. Audit a candidate-dependent precision target using independent release-date clusters, not a promised fixed sample size. Freeze a prospective chronology and full-support exclusion against prior scored campaigns; specify the primary signed-return MAE contrast, checkpoint selection and date-block uncertainty before labels are accessed. The [confirmation rules and metadata gate](../../docs/CONFIRMATION_EVALUATION_RULES.md) are prepared but the candidate and independent cohort remain unready. See the [generated evidence table](evidence-table.md) for the separate training-fold, validation and confirmation statuses. The fixed price comparisons, corrected encoding comparisons, and four event-module refits with fixed early price foundations and development scoring are complete. The distinct [all-price-training pipeline refit](../../results/event-distribution-full-refit-v1/summary.md) is complete and its reused-development score is not independent confirmation. Preserve their negative and inconclusive findings; do not use reused development to select another favorable architecture. Focus remaining work on the documented timing, text-version, exposure and independent-cohort gates. Preserve pinball as a separately declared secondary question. Independent confirmation requires a justified new cohort and exposure audit, not reuse of the reserved 172 as an untouched test.
