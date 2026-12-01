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

## Historical stored text scope

| Audited cohort | Stored source = model | More than 2,048 tokens | Overlap with 31 recent candidates |
|---|---:|---:|---:|
| 320 training/development documents | 148 | 133 | 0 |

The historical evidence ledger contains tiers of different strength; the recent 31-candidate audit covers a separate population and cannot certify the historical rows. The audit does not newly certify first-publication times or exact bytes at the decision; D01 remains partial. Source: [corpus audit](../../results/fed-text-corpus-scope-v1/summary.md) and [aggregates](../../results/fed-text-corpus-scope-v1/aggregates.json).

## Source version audit — metadata, not forecasting

Current official HTML: 31 documents (15 statements, 16 minutes); 4 partial PDF cross-format checks; 1 of 31 sources has a verified same-day capture, 608 seconds after release, whose normalized paragraphs and numeric multiset match current text; 0 release-time or five-minute versions verified. This is not byte equality; the other 30 sources have no verified capture in this audit. Source: [version metrics](../../results/fed-text-version-information-v1/metrics.json) and [audit](../../results/fed-text-version-information-v1/summary.md).

## Independent confirmation — not performed

No frozen eligible cohort or candidate and no confirmation score. The repeatedly used validation and exposed reserved Fed period cannot serve as an independent test. See [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).
