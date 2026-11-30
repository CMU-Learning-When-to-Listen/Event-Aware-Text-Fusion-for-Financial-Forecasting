# Certified MAE + L2 linear reference: train-only CV

All 72 horizon-level fits passed the independently computed optimization certificate. The largest primal-dual gap was 2.82e-10 normalized units; the largest equality violation was 1.04e-16, and the maximum bound violation was 0. All four MAE + L2 feature recipes selected alpha 10000 on the same training folds; the matched Ridge recipes also selected 10000.

| Features | MAE + L2 (bp) | Ridge (bp) |
|---|---:|---:|
| Metadata | 15.8840 | 15.5882 |
| Price + metadata | 15.9302 | 15.6300 |
| Price + metadata + full text | 17.0139 | 16.8476 |
| Price + metadata + text change | 16.0496 | 15.7657 |

The previously recorded TrainMedian reference is 15.8794 bp. Scores are pooled across the three expanding, support-purged training folds, and those same folds selected alpha; they are **not independent performance estimates**. All alpha/fold scores and certificates appear in [metrics](metrics.json). Recomputed Ridge matched the prior training reference to 0 bp maximum across 120 pooled and fold values (tolerance 1e-9); fold metadata matched exactly.

This removes the optimizer-convergence concern for the declared MAE + L2 recipe, but does not establish an improvement or a causal loss-only effect: target normalization and penalty convention differ from squared-error Ridge. Historical Qwen vectors use raw-content-v1; corrected v2 has not been market encoded, so this is not canonical Qwen performance. Prior-document features reflect available cache history, not complete public history. The cache aggregate metadata contains historical validation metadata and the older public reference included validation summaries. This run did not open raw validation/test NPZ or JSONL files or read new validation/test labels or predictions.

Source closure, inputs, numerical environment, compute time, and frozen protocol hash are in [provenance](provenance.json). The run used 5.75 s wall and 7.13 s CPU under the 180 s CPU budget.
