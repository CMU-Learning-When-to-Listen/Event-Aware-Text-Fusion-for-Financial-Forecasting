# Saved development-set influence diagnostic

Owner Nicole. Exploratory analysis of saved predictions from `fed-price-text-references-v1` on the reused `FED-PX6TX-ALL-CAL-REL5-EMB-v1` validation cohort, 149 documents and 125 dates. The price baseline is `none+PriceFeatures~none~Ridge`; Full and Delta are `Qwen3-Embedding-0.6B(frozen)+PriceFeatures~TokenWeightedPool~Ridge` and `Qwen3-Embedding-0.6B(frozen)+PriceFeatures~PastChangePool~Ridge`, respectively. No new training or held-out test scoring. Historical text vectors use custom `raw-content-v1` input framing, not the corrected model-default protocol; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md).

The global mean 20/30-minute MAEs exactly reproduce the published six decimals: Price+Metadata **18.338819**, Full **18.457273**, Delta **18.266538** bp. Gains versus Price+Metadata are −0.118454 and +0.072281 bp. All 125 whole-date deletions preserve these respective signs: Full range [−0.173291, −0.043004], Delta [+0.015118, +0.098169] bp. This establishes neither statistical significance nor independent confirmation; the original paired intervals cross zero.

Absolute date contributions are concentrated differently. For Full, the largest 1/5/10 dates account for 3.66%/12.65%/22.24% of total absolute contribution; for Delta, 19.95%/55.91%/76.17%. Thus Delta's small aggregate gain is sensitive to a few dates in magnitude, though no single date deletion reverses it. These shares use absolute signed date contributions, not shares of net gain. Date-level values remain private.

![Whole-date deletion gain ranges against Price + Metadata, with full-cohort gains marked.](figure.png)

Each group uses the original inverse-instant document weights, normalized within that group; no equal-date reweighting. Gain is baseline MAE minus arm MAE, so positive favors the text arm. Years follow `market_et`; types follow event ID prefixes. Values in bp are rounded to six decimals. Direction varies by both year and type for both comparisons; these descriptive groups are not selection criteria.

## Year

| Group | Documents | Dates | Price + Metadata MAE | Full MAE | Delta MAE | Full gain | Delta gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 30 | 27 | 10.732788 | 11.685277 | 10.538391 | -0.952489 | +0.194397 |
| 2020 | 74 | 61 | 24.057054 | 23.762679 | 23.964058 | +0.294375 | +0.092996 |
| 2021 | 45 | 37 | 14.179387 | 14.384445 | 14.234427 | -0.205057 | -0.055040 |

## Event type

| Group | Documents | Dates | Price + Metadata MAE | Full MAE | Delta MAE | Full gain | Delta gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| speech | 76 | 71 | 16.309616 | 16.447491 | 16.308680 | -0.137876 | +0.000935 |
| board | 33 | 31 | 23.845809 | 23.593051 | 23.865587 | +0.252758 | -0.019778 |
| stmt | 18 | 18 | 18.364537 | 18.865428 | 17.268165 | -0.500891 | +1.096372 |
| min | 11 | 11 | 22.895270 | 23.128841 | 23.360343 | -0.233572 | -0.465073 |
| testimony | 11 | 11 | 13.650371 | 13.968033 | 13.640259 | -0.317662 | +0.010111 |
| unknown | 0 | 0 | — | — | — | — | — |

`stmt` denotes FOMC statements, `min` minutes, `board` Board monetary releases. Unknown is retained as an empty category. The protocol fixed all groups and diagnostics before calculation; no result-dependent exclusions. Validation has been repeatedly reused; groups are small, overlap in dates, are not independent, and entail multiple comparisons. Results cannot justify retuning or selecting a favorable subset. The original text timing and coverage limitations still apply. [Metrics](metrics.json) and [provenance](provenance.json) contain aggregate evidence only.
