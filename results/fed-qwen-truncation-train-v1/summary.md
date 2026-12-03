# Corrected Qwen prefix versus full content on original-training folds

The corrected `model-default-v2` full-content Ridge reference had lower pooled development error than the 2,048-token prefix reference, but both had higher error than the same price-plus-metadata reference. This is a bounded, previously exposed training-period analysis; it does not establish a predictive advantage or an independent text-value finding.

All three comparisons use `FED-PX6TX-ALL-CAL-REL5-EMB-v1`, 171 original-training documents, identical past-only price and event metadata, the same availability features, and equal mean 20/30-minute cumulative-return MAE in basis points. Three expanding date-grouped folds with complete physical-support purging produce 129 out-of-fold documents. Selection uses the pooled inverse-release-instant-weighted MAE on those same folds; the results are therefore selection-biased development scores.

| Forecast | Alpha 1 | Alpha 100 | Alpha 10,000 |
|---|---:|---:|---:|
| `none+PriceFeatures~none~Ridge` | 37.408785 | 19.537750 | 15.630001 |
| Corrected Qwen prefix + price/metadata | 61.807914 | 37.778183 | 17.388167 |
| Corrected Qwen full + price/metadata | 48.699786 | 32.330764 | 17.240173 |

![Grouped selected-alpha MAE for three training-period folds and pooled documents; both text arms exceed price plus metadata in every fold.](figure.png)

All three arms select alpha 10,000, the largest candidate; ties would select the larger alpha. The full-minus-prefix difference at that alpha is −0.147994 bp, with fold-specific full-minus-prefix differences of −0.464958, +0.388944 and −0.375516 bp. The direction changes across folds. These conditional comparisons do not support choosing a favorable fold or concluding that either representation will improve later forecasts.

The prefix uses one embedding of the first 2,048 **Qwen content-token IDs**. The full reference encodes nonoverlapping chunks of up to 1,024 content tokens, takes their content-token-weighted mean, then L2-normalizes. Sixty-two of 171 documents exceed 2,048 content tokens. Because the comparison changes both content coverage and the chunking/pooling procedure, it is a **package comparison**, not an isolated causal estimate of truncation. Qwen token limits are not equivalent to the same number of tokens from a different tokenizer; chunks are not guaranteed linguistic paragraphs.

For each fold and alpha, weighted StandardScaler and LSQR Ridge are fitted only on that fold's fitting documents. All 27 fits have finite normal-equation certificates; the maximum relative residual is 1.0482e−7. Separate independent NumPy aggregation of the retained private predictions reproduced all nine pooled errors within 3.6e−15 bp. The unchanged PriceMetadata score 15.630001 bp also matches the previously reported same-fold reference. Full fold, alpha, horizon and certificate results are in [metrics](aggregate/metrics.json), with input, model and source fingerprints in [provenance](aggregate/provenance.json). Per-event forecasts, truths and event IDs remain private. No original validation or test cohort was opened.

The retrieved supplier bar labels and historical text availability remain inferred; the modern encoder's pretraining vintage, small event count, overlapping windows and repeated development exposure limit interpretation. A negative or positive difference here does not establish whether a more expressive predictor could use the omitted content.
