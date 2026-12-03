# Evidence table — generated from saved aggregate metrics

Run `python report/final/generate_evidence_table.py` from the repository root to regenerate. The rows answer different questions; do not rank scores across sections. Event MAE is release-instant-weighted over20/30 minutes; the dense price table is window-weighted over six5-minute horizons. All errors are in basis points, lower is better.

## Dense price optimization - exposed development

| Frozen forecast | Mean six-horizon MAE (bp) |
|---|---:|
| Selected aligned-MAE Transformer | 10.433961 |
| Fresh SmoothL1 Transformer | 10.435478 |
| TrainMedian | 10.439788 |
| Persistence | 10.449489 |

Seven candidates were chosen using a separate earlier selection fold. The small differences have no new paired uncertainty interval and are not independent confirmation. Source: [price metrics](../../results/calendar-optimization-colab-v1/metrics.json).

## Original price schedule — fit and selection only

| Checkpoint | Fit MAE (bp) | Selection MAE (bp) |
|---|---:|---:|
| Selected epoch25 | 12.445185 | 6.609677 |
| Final epoch60 | 11.659571 | 6.676368 |

Continued fitting does not improve the selected forecast. No2018–2019 score or independent outcomes were opened. This does not certify global convergence. Source: [full-schedule metrics](../../results/calendar-full-schedule-v1/metrics.json).

## Matched DEC reader — original-training development

| Selected head | Updates | Development MAE (bp) |
|---|---:|---:|
| PriceOnly | 125 | 13.823500 |
| MLP-Metadata | 0 | 13.886058 |
| MLP-Text | 0 | 13.886058 |
| Attn-Metadata | 0 | 13.886058 |
| Attn-Text | 0 | 13.886058 |

The57 development documents on55 dates also select stopping. Zero text/metadata gain follows from identical zero corrections, not zero uncertainty about language information. Source: [DEC reader metrics](../../results/fed-dec-reader-train-v1/metrics.json).

## Original-training chronological folds — recipe selection

| Fixed Ridge reference | Selected pooled MAE (bp) |
|---|---:|
| Price + metadata | 15.630001 |
| Price + metadata + TF-IDF | 16.713815 |

These scores include selection on the same folds and are not independent estimates. Source: [lexical metrics](../../results/fed-lexical-reference-v1/metrics.json).

## Reused validation — exploratory

| Reference on the same 149 documents | MAE (bp) |
|---|---:|
| Price + metadata | 18.338819 |
| Price + metadata + full text | 18.457273 |
| Price + metadata + past text change | 18.266538 |

Past-change gain over price + metadata: 0.072281 bp; exploratory 10-date-block 95% interval [-0.061149, 0.210708]. Historical custom Qwen input policy; the interval does not establish an advantage. Source: [Fed reference metrics](../../results/fed-price-text-references-v1/metrics.json).

The separately trained joint-reader pilot selected zero updates in all 5 arms, so identical forecasts do not test a nonzero text contribution. Source: [pilot metrics](../../results/fed-joint-reader-pilot-v1/metrics.json).


## Corrected framing — reused development

| Fixed reference on the same 149 documents | MAE (bp) |
|---|---:|
| Price + metadata | 18.338819 |
| Model-default text change | 18.335125 |

Gain versus PriceMetadata: 0.003694 bp; exploratory 5-date 95% interval [-0.334877, 0.312349] and 10-date interval [-0.313620, 0.279395]. Both cross zero. Source: [framing metrics](../../results/fed-qwen-development-framing-v1/metrics.json).

## Corrected prefix/full — original-training folds

| Fixed reference | Selected pooled MAE (bp) |
|---|---:|
| Price + metadata | 15.630001 |
| Corrected prefix 2,048 | 17.388167 |
| Corrected full content | 17.240173 |

These are selected and scored on the same training folds. Full versus prefix also changes chunking and pooling, so it is a package comparison. Source: [prefix/full metrics](../../results/fed-qwen-truncation-train-v1/aggregate/metrics.json).

## Matched paragraph and single-pass prefix — 128 training-fold events

| Fixed representation | Selected pooled MAE (bp) |
|---|---:|
| Price + metadata | 15.502094 |
| Continuous full | 17.166111 |
| Full paragraph | 16.876695 |
| Paragraph prefix 2048 | 17.036800 |
| Single-pass First2048 (post-result supplement) | 17.312674 |

All 170 eligible documents share the same three original-fold intersections and 128 OOF events. The single-pass arm was specified after the other outcomes; coverage, tokenization and pooling differ. The same folds select and report alpha, with no independent conclusion. Sources: [four-arm metrics](../../results/fed-qwen-paragraph-comparison-v1/metrics.json), [supplement metrics](../../results/fed-qwen-paragraph-prefix-supplement-v1/metrics.json).

## Literal-paragraph reader — 56 selection documents

| Fixed reader | Selected updates | Selected MAE (bp) |
|---|---:|---:|
| PriceOnly | 125 | 13.504908 |
| MLP-Metadata | 0 | 13.581364 |
| MLP-Text | 0 | 13.581364 |
| Attn-Metadata | 0 | 13.581364 |
| Attn-Text | 0 | 13.581364 |

Both text readers and matched metadata partners select zero; their identical predictions are algebraic, not zero uncertainty about text. These 56 original-training documents select the checkpoints. Source: [reader metrics](../../results/fed-paragraph-reader-train-v1/metrics.json).

## Synthetic semantic trainability — fit only, no market labels

| Condition | Best normalized synthetic MAE |
|---|---:|
| Metadata | 1.000000 |
| TextNative | 0.064395 |
| TextStd32 | 0.043230 |

At initialization the semantic-to-structural token RMS ratio is 0.798% at scale 1 and 25.52% at scale 32. Both text scales fit the artificial signal; this unlabeled geometry and synthetic fit do not establish a cause of the market outcome. Sources: [scale preflight](../../results/event-semantic-scale-preflight-v1/aggregate.json), [synthetic provenance](../../results/event-semantic-trainability-v1/provenance.json).

## Paragraph event-token arms — same 56 selection documents

| Arm | Selected pass | Median MAE (bp) | Mean pinball (bp) |
|---|---:|---:|---:|
| Price | 0 | 13.486282 | 4.262210 |
| Metadata | 10 | 13.457913 | 4.519149 |
| TextNative | 10 | 13.458012 | 4.518426 |
| TextStd32 | 0 | 13.486282 | 4.262210 |

Primary TextStd32 gain over Metadata (Metadata MAE minus TextStd32 MAE): -0.028369 bp; 5-date interval [-0.459021, 0.407393] and 10-date [-0.354483, 0.306372]. Native versus Metadata gain: -0.000098 bp; 5-date interval [-0.013233, 0.011212], 10-date [-0.009246, 0.008701]. Intervals are exploratory and unadjusted; these same 56 documents selected each checkpoint. TextStd32 selects zero and equals Price by construction. Pinball is secondary and cannot replace the primary MAE outcome. Source: [paragraph event metrics](../../results/event-distribution-paragraph-train-v1/metrics.json).

## Integrated event-token forecasting — reused development

| Foundation | Event input | 20/30-minute MAE (bp) |
|---|---|---:|
| joint | Price | 18.493141 |
| joint | Metadata | 19.384332 |
| joint | Text | 19.642828 |
| detached | Price | 18.341463 |
| detached | Metadata | 21.523019 |
| detached | Text | 22.045310 |

Primary joint Text versus Metadata gain: -0.258496 bp; exploratory 5-date 95% interval [-0.738910, 0.320438] and 10-date interval [-0.733024, 0.225542]. Four event modules were refit on 171 original-training documents using fixed early price foundations and scored on 149 previously exposed development documents. The all-price-training refit is reported separately below. The primary result does not establish a text advantage; intervals are percentile date-block bootstrap, 2,000 resamples, unadjusted for multiplicity. Different selected pass budgets and foundations limit component attribution. Source: [fusion metrics](../../results/event-distribution-fusion-v1/final-metrics.json) and [result](../../results/event-distribution-fusion-v1/summary.md).

Joint Text nominal 80% interval coverage is descriptive; its six-horizon pinball loss is higher than joint Price. Neither coverage alone nor cross-foundation differences establish text or risk success.

## Full-training event-token refit — repeated development

| Foundation | Event input | 20/30-minute MAE (bp) |
|---|---|---:|
| joint | Price | 18.295773 |
| joint | Metadata | 20.358044 |
| joint | Text | 20.191992 |
| detached | Price | 18.212007 |
| detached | Metadata | 21.446696 |
| detached | Text | 22.073173 |

Primary joint Text versus Metadata gain: +0.166052 bp; exploratory 5-date 95% interval [-0.287721, 0.544518] and 10-date interval [-0.195945, 0.543360]. Both cross zero; joint Text has higher error than joint Price. The 149 documents are reused development, not independent confirmation. Source: [full-refit metrics](../../results/event-distribution-full-refit-v1/metrics.json) and [summary](../../results/event-distribution-full-refit-v1/summary.md).

Constant references: Persistence 18.319422 bp; full-price-training median 18.297646 bp; event-training weighted median 18.302051 bp. Both price foundations' paired 5/10-date intervals against all three constants cross zero, so no reliable price advantage is established.

The verified 205,201 full-training price windows include 70 outside the earlier 205,131-window purged-fold union (35 at each of the 2016 and 2018 internal boundaries). Fixed joint/detached foundation passes are 9/19; event passes are 20/20/30/40 on all 171 documents. Coverage, scaling and replay all change together versus the early-foundation package.

## Full-refit semantic interventions — reused 149 development documents

| Contrast | Matched documents | Real-text gain (bp) | 10-date 95% interval |
|---|---:|---:|---|
| Real versus semantic zero | 149 | -0.028570 | [-0.070204, 0.012641] |
| Real versus earlier donor | 142 | -0.011220 | [-0.035632, 0.013168] |

These 149 outcomes were repeatedly exposed; the donor contrast uses only its 142 matched rows. Intervals are exploratory and unadjusted. Source: [intervention metrics](../../results/event-distribution-full-content-controls-v1/metrics.json).

## Policy-paragraph interventions — original-fit outputs only

| Fixed TextNative intervention | Fit documents | Mean absolute 20/30 prediction change (bp) |
|---|---:|---:|
| Policy paragraph zero | 60 | 0.008374 |
| Policy zero, matched subset | 13 | 0.008548 |
| Matched paragraph zero | 13 | 0.005932 |
| Swap policy and matched paragraph | 13 | 0.001819 |

The 13 control paragraphs have cached original content-token counts within 10% of their corresponding policy paragraphs; they are not exact token-count matches. Zeroing and swapping are artificial slot interventions. Metadata and zero-head TextStd32 median and quantile outputs remain exactly invariant. This fit-only fixed-checkpoint sensitivity has no market-outcome scoring and is not accuracy, semantic correctness or a direction test; numeric and directional edits remain unexecuted and E05 remains partial. Source: [policy paragraph Phase A](../../results/fed-text-semantic-counterfactual-v1/metrics.json).


## No-price text reference — reused 149 development documents

The separately trained no-price Metadata and Text+Metadata references score 18.313757 and 18.973935 bp; text gain -0.660178 bp with 10-date interval [-1.251268, -0.046456]. Text+Metadata is not pure text; linear and neural models do not isolate a price-backbone cause. These 149 outcomes were repeatedly exposed. Intervals are exploratory and unadjusted. Source: [no-price metrics](../../results/fed-text-only-corrected-ridge-v1/metrics.json).

## Historical stored text scope

| Audited cohort | Stored source = model | More than 2,048 tokens | Overlap with 31 recent candidates |
|---|---:|---:|---:|
| 320 training/development documents | 148 | 133 | 0 |

The historical evidence ledger contains tiers of different strength; the recent 31-candidate audit covers a separate population and cannot certify the historical rows. The audit does not newly certify first-publication times or exact bytes at the decision; D01 remains partial. Source: [corpus audit](../../results/fed-text-corpus-scope-v1/summary.md) and [aggregates](../../results/fed-text-corpus-scope-v1/aggregates.json).

## Source version audit — metadata, not forecasting

Current official HTML: 31 documents (15 statements, 16 minutes); 4 partial PDF cross-format checks; 1 of 31 sources has a verified same-day capture, 608 seconds after release, whose normalized paragraphs and numeric multiset match current text; 0 release-time or five-minute versions verified. This is not byte equality; the other 30 sources have no verified capture in this audit. Source: [version metrics](../../results/fed-text-version-information-v1/metrics.json) and [audit](../../results/fed-text-version-information-v1/summary.md).

## Independent confirmation — not performed

No frozen eligible cohort or candidate and no confirmation score. The repeatedly used validation and exposed reserved Fed period cannot serve as an independent test. See [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).


## Volatility-aware semantic innovation — same 142 exposed development documents

| Frozen forecast | 20/30-minute MAE (bp) |
|---|---:|
| Persistence | 18.525132 |
| GlobalPrice | 18.513250 |
| LocalPrice | 18.118385 |
| Metadata | 18.118385 |
| Text | 18.118385 |

Local price minus Persistence improvement: +0.406747bp; 5-date interval [-0.04783624450596946, 1.0201013448714964]; 10-date interval [-0.04446434912482989, 0.917504500561247]. Both include zero. Metadata and Text select zero passes and equal Local exactly; this is not evidence of precise zero information in all text.

| Native event head | Passes / updates | Selected pass | Initial fit MAE | Final fit MAE | Final selection MAE |
|---|---:|---:|---:|---:|---:|
| metadata | 200 / 800 | 0 | 27.129032 | 13.200711 | 28.150707 |
| text | 200 / 800 | 0 | 27.129032 | 2.568013 | 16.906805 |

This package completed native training and fixed-exposure all-training refits. Local interval scores improve over Global but not over the initial local-scale interval; no learned risk improvement is established. Source: [development metrics](../../results/volatility-semantic-innovation-v1/metrics.json) and [native trajectories](../../results/volatility-semantic-innovation-v1/native-aggregate.json).


## Restored SEP text — fixed architecture and unchanged price inputs

Sixteen training and four later-development documents receive appended SEP text. Native fitting MAE falls from 27.129032 to 2.320282bp over200 passes; selection MAE rises from 13.651972 to 15.240547bp. Selected pass: 0.

On the same 142 repeatedly exposed development documents, restored Text, body-only Text, and Metadata each score 18.118385bp. Their forecasts are exactly equal because zero correction was selected. The source repair did not produce a selected improvement; this is neither an independent test nor proof that all policy language is uninformative. Source: [restoration metrics](../../results/fed-sep-text-restoration-v1/metrics.json).

## Eight new2026 dates — conditional, not certified confirmation

| Frozen path |20/30-minute MAE(bp)|
|---|---:|
|Persistence|9.235015|
|GlobalPrice|9.038276|
|LocalPrice|9.421733|
|Metadata|9.421733|
|Text|9.421733|
|NoPriceMetadata|9.674087|
|TextOnly|9.101306|

No fitting or selection on these eight dates. Current text/version and data-arrival assumptions remain conditional; ten-date block is ineligible. Local-price improvement does not transfer. Secondary no-price text contrast is positive but unresolved. [Source](../../results/fed-spx-conditional-forward-2026-v1/summary.md).
