# Fit-only loss-gradient influence diagnostic

**Normalized SmoothL1 places more relative gradient-norm mass on large-return windows than aligned MAE, but the most extreme1% do not account for most of that mass.** This is a frozen-checkpoint mechanism check, not evidence of forecast improvement or the cause of the project's weak generalization.

## Fixed inputs and computation

Use the selected epoch25 weights from the completed60-epoch price trajectory, the pinned native fit cache, and identical FP32 evaluation for both losses. The population is all144,244 fit windows in2008–2015; no selection arrays or later cohort are loaded. The analytic gradients include the shared final linear readout weights and bias, with correct six-horizon averaging and target-scale factors. Two synthetic tests match the formulas to per-window autograd and verify the metadata-only sampling rule.

Full-network gradient norms and directions are separately computed on1,024 fixed examples:128 evenly spaced positions within each fit year. These sampled statistics are not full-population estimates with a sampling confidence guarantee. No parameter or optimizer update occurs. One H200 job completed with exit0 (53seconds scheduler elapsed,25.48seconds inside the diagnostic).

## Observed norm mass

Target magnitude is the mean absolute six-horizon target return. Its fit-population50th/90th/99th percentiles are8.40746/26.18099/69.98774bp. Strata below use those same thresholds.

| All-fit target-magnitude stratum | Windows | SmoothL1 share of summed readout-gradient norms | Aligned-MAE share |
|---|---:|---:|---:|
| At or below50th percentile | 72,122 | 22.39% | 42.68% |
| 50th–90th | 57,697 | 55.67% | 44.86% |
| 90th–99th | 12,982 | 19.57% | 11.16% |
| Above99th | 1,443 | 2.38% | 1.30% |

Thus the largest10% contribute about21.95% versus12.46% of summed readout norms under SmoothL1 versus MAE. The largest1% alone contributes2.38% versus1.30%. **Summing individual gradient magnitudes ignores cancellation and is not the net mini-batch update or AdamW influence.** It cannot establish that these observations caused overfitting.

The fixed full-network sample shows the same direction of relative weighting. Only seven sampled windows fall above the population99th-percentile threshold; their shares are1.53% and0.81%. The median cosine between the two full-network gradients is0.99973, but the mean is0.87787 and some directions oppose, so the losses are not interchangeable.

![Gradient norm mass by target magnitude, with population readout and sampled full-network results separated](norm-mass.png)

## Verification and limits

The private per-window scalar arrays and sample indices are retained with a SHA256. CPU recomputation verifies the fingerprint, counts, fixed128-per-year sample, magnitude thresholds, year summaries and strata. Population stratum reductions are recomputed in FP64; producer FP32 means and sums are checked with a few-ulp relative tolerance rather than relabeled bitwise identical.

The checkpoint was trained using BF16 autocast and dropout; this diagnostic uses FP32 eval with TF32 and MHA fastpath disabled. No-grad and autograd may still choose different kernels. The results characterize local gradients at one selected checkpoint. They do not certify convergence, replace the completed training comparisons, explain every failure, or establish the financial information value of text.

This completes the bounded B05 loss/influence diagnostic. Together with the full-schedule result, it supplies direct evidence about optimization behavior while leaving independent predictive advantage unestablished.

[Metrics](metrics.json), [provenance](provenance.json), [CPU verification and plotting](analyze.py), [frozen protocol](../../experiments/price-loss-influence-v1/README.md), [full-schedule result](../calendar-full-schedule-v1/summary.md).
