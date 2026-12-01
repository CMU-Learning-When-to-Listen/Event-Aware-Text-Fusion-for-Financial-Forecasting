# Full-training event distribution refit: repeated-development result

No reliable signed-return MAE advantage over the simple references is established on this repeatedly exposed development set. The previously specified primary contrast is joint text versus joint metadata. Its paired gain is **+0.166052 bp**; positive favors text. Both exploratory intervals include zero and do not resolve an improvement. This is a repeatedly exposed 149-document development comparison, not independent confirmation or a new basis for choosing the winner.

| Foundation | Input | 20/30-minute MAE (bp) |
|---|---|---:|
| joint | Price | 18.295773 |
| joint | Metadata | 20.358044 |
| joint | Text | 20.191992 |
| detached | Price | 18.212007 |
| detached | Metadata | 21.446696 |
| detached | Text | 22.073173 |

| Comparison | Paired gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---|---|
| Joint text vs metadata (primary) | +0.166052 | [-0.2877, +0.5445] | [-0.1959, +0.5434] |
| Detached text vs metadata | -0.626477 | [-2.0194, +0.6254] | [-1.8848, +0.6165] |
| Joint text vs price | -1.896218 | [-3.7992, -0.2697] | [-3.7637, -0.3498] |

![Six price, metadata and text forecast MAEs and paired text-versus-metadata intervals on reused development.](figure.png)

The original full training period contains 205,201 calendar-valid price windows. The previous three purged folds contain 205,131; 70 additional windows cross the two internal fold boundaries. Both foundations start from the same initialization and use the frozen 60-pass schedule but stop at the previously selected **9 joint** and **19 detached** full passes. Full-training input scale is 54.641798656; six target scales are retained in [metrics](metrics.json). The event refits start afresh and use all 171 permitted original-training documents and a weighted full-training metadata scaler. A metadata-only support audit found a 10175-minute gap between the full-training support end and the earliest conservative EMB development-history bar end; it read only `anchor_times` and `past_minutes`, not the 149 targets.

| Event refit | Fixed passes | Updates | Event examples | Dense replay examples |
|---|---:|---:|---:|---:|
| joint-Metadata | 20 | 120 | 3420 | 245760 |
| joint-Text | 20 | 120 | 3420 | 245760 |
| detached-Metadata | 30 | 180 | 5130 | 368640 |
| detached-Text | 40 | 240 | 6840 | 491520 |

The separately fitted constant references provide secondary context; they did not enter model selection or change the primary contrast:

| Constant reference | 20/30-minute MAE (bp) |
|---|---:|
| Persistence | 18.319422 |
| Full-price-training median | 18.297646 |
| Event-training weighted median | 18.302051 |

| Secondary comparison | Price gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---|---|
| joint price vs Persistence | +0.023649 | [-0.2894, +0.3260] | [-0.2737, +0.3096] |
| joint price vs full-price median | +0.001873 | [-0.2952, +0.2873] | [-0.2598, +0.2498] |
| joint price vs event median | +0.006278 | [-0.2896, +0.2880] | [-0.2492, +0.2537] |
| detached price vs Persistence | +0.107415 | [-0.3539, +0.7242] | [-0.3786, +0.7194] |
| detached price vs full-price median | +0.085639 | [-0.3823, +0.7136] | [-0.3988, +0.7016] |
| detached price vs event median | +0.090044 | [-0.3737, +0.7124] | [-0.3906, +0.6973] |

Positive gain means the named frozen price path has lower error than the constant. Both intervals cross zero for all six comparisons; these descriptive results do not establish a reliable price advantage over Persistence or either training median.

These prior-selected budgets differ between arms; the resulting comparisons do not establish a fixed-budget causal component effect. Complete training curves, exposure and optimizer diagnostics are retained in [metrics](metrics.json). The original [fixed-early-foundation comparison](../event-distribution-fusion-v1/summary.md) remains unchanged. The new comparison changes price training coverage, input and target normalization, and replay population together; it cannot isolate the effect of training-data quantity.

Intervals use 2,000 circular date-block resamples with fixed 5- and 10-date blocks and no multiple-comparison correction. Development outcomes were repeatedly examined; timestamps, bar labels and historical text versions remain uncertain. No independent confirmation, reliable economic benefit or profitability follows from this result. All six horizons, distribution diagnostics and predeclared paired comparisons remain in [metrics](metrics.json), with non-secret source and artifact hashes in [provenance](provenance.json). Private event predictions, outcomes and model weights are not published.
