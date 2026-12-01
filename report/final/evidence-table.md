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

## Source version audit — metadata, not forecasting

Current official HTML: 31 documents (15 statements, 16 minutes); 4 partial PDF cross-format checks; 1 of 31 sources has a verified same-day capture, 608 seconds after release, whose normalized paragraphs and numeric multiset match current text; 0 release-time or five-minute versions verified. This is not byte equality; the other 30 sources have no verified capture in this audit. Source: [version metrics](../../results/fed-text-version-information-v1/metrics.json) and [audit](../../results/fed-text-version-information-v1/summary.md).

## Independent confirmation — not performed

No frozen eligible cohort or candidate and no confirmation score. The repeatedly used validation and exposed reserved Fed period cannot serve as an independent test. See [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).
