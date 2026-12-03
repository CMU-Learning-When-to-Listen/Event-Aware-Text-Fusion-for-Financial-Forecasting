# Event distribution fusion: frozen development result

Four frozen event-module refits with fixed early price foundations and one finite scoring batch completed on 149 previously exposed development documents (125 release dates, 139 release instants). Real text did not improve on either matched metadata or the corresponding frozen price path in this batch.

| Foundation | Input | 20/30-minute MAE (bp) |
|---|---|---:|
| Joint | Price | 18.493 |
| Joint | Metadata | 19.384 |
| Joint | Text | 19.643 |
| Detached | Price | 18.341 |
| Detached | Metadata | 21.523 |
| Detached | Text | 22.045 |

MAE is the equal-instant weighted average of the 20- and 30-minute median absolute errors. The event pairs use the same document slots, masks, ages and availability metadata; the metadata control removes semantic vectors. Price rows use the corresponding immutable foundation.

| Frozen refit | Selected passes | Optimizer updates | Event examples |
|---|---:|---:|---:|
| joint-Metadata | 20 | 120 | 3420 |
| joint-Text | 20 | 120 | 3420 |
| detached-Metadata | 30 | 180 | 5130 |
| detached-Text | 40 | 240 | 6840 |

The durations were selected on 57 internal development documents after fitting on 114; each fixed-duration refit used all 171 training documents and one shared release-weighted metadata scaler. The common scaler was reconstructed from stored float32 standardized metadata; its mean and scale agree with a raw-metadata recomputation to within the recorded tolerance. Pairwise initial tensors and frozen foundation tensors match. The different selected durations prevent a fixed-budget component attribution.

| Comparison | Gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---:|---:|
| Joint text vs metadata (primary) | -0.258 | [-0.739, +0.320] | [-0.733, +0.226] |
| Detached text vs metadata | -0.522 | [-1.295, +0.231] | [-1.271, +0.223] |
| Joint text vs price | -1.150 | [-2.310, +0.018] | [-2.317, -0.119] |
| Joint minus detached text gain | +0.264 | [-0.644, +1.263] | [-0.660, +1.112] |

Positive gain favors the named candidate. The primary text-versus-metadata intervals cross zero. For joint text versus price, the 5-date interval crosses zero and the 10-date interval does not; that sensitivity does not establish a stable significant difference. Joint event arms have lower MAE than detached event arms here, but this cross-foundation comparison is a package comparison and does not establish a text mechanism; both interaction intervals cross zero.

These are exploratory percentile intervals from 2,000 circular date-block resamples, with no multiple-comparison correction. The development cohort and outcomes have been exposed in prior analyses; selection, information-clock and text-version uncertainty limit interpretation. This result does not establish generalization or causation. The full set of nine paired comparisons plus the interaction, all six horizon metrics, pinball loss and interval coverage are in [final-metrics.json](final-metrics.json).

As secondary distribution diagnostics, joint Text’s nominal 80% interval covered 80.3% of targets, while its six-horizon mean pinball loss was 5.139 bp compared with 5.083 bp for joint Price. Coverage alone does not establish better forecasts.

The frozen prediction receipt records that labels were not opened during prediction. The private predictions and labels remain private; source, input, checkpoint, prediction and freeze hashes are in [provenance.json](provenance.json). The independent CPU audit reproduced the saved metrics and intervals using the same seed and date-block method. Earlier inner-selection evidence is preserved in [internal-selection.md](internal-selection.md).

The finite batch is complete. Cloud synchronization for the ten new tracking runs remains pending; the earlier synchronized runs are separate.

A subsequent fixed-weight, target-free content probe exactly replayed both
Text paths and their quantiles on the same149 feature-only inputs. Removing
all semantic channels changed the unweighted mean20/30 prediction magnitude
by0.1288bp for joint Text and1.9585bp for detached Text. Valid chunk-order
reversal changed it by0.0237/0.1308bp. Thus these fitted paths respond to
semantic vectors and their placement; response is not evidence of correct
meaning or useful forecasts. Zero vectors are an artificial intervention.
No outcomes or MAE were opened by this probe. [Aggregate sensitivity and hashes](content-sensitivity.json).

The dense foundations fit144244 pre2016 price windows and use2016–2017 for
selection. The171-event refits above do not refit those foundations on the
complete original-training price period. The separate full-price-period
refit is still required by the final-pipeline contract; this fixed-foundation
comparison remains valid within its stated scope.
