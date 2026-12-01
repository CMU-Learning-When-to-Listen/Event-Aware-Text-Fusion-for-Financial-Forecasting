# Completed original 60-epoch price schedule

**Continuing optimization improved training fit but did not improve the selected forecast.** The original cosine trajectory completed epoch60. Its lowest complete-epoch selection MAE remains at epoch25. This supports retaining that checkpoint for the next train-only text comparison; it is not an independent forecast improvement.

| Reference | Fit MAE (bp) | Selection MAE (bp) |
|---|---:|---:|
| Persistence | 12.597308 | 6.638034 |
| Training median | 12.591160 | 6.626303 |
| Cosine, selected epoch25 | 12.445185 | 6.609677 |
| Cosine, final epoch60 | 11.659571 | 6.676368 |

These are mean six-horizon cumulative-return MAEs on144,244 fit windows (2008–2015) and36,032 selection windows (2016–2017), using the identical native input cache. Fit and selection cover different market periods; their absolute error levels are not a controlled generalization-gap comparison.

## Question and fixed continuation

The earlier matched learning-rate diagnostic ended while its cosine branch was still improving. This run completes that branch's **already specified** 60-epoch schedule without another hyperparameter candidate. It restores the exact epoch25 model, fused AdamW state, next permutation, shuffle generator and CPU/CUDA RNG. It retains the128-dimensional, four-layer prediction-token Transformer, batch2048, aligned MAE objective, original warmup/cosine schedule and fit-only scales.

The parent checkpoint and source/cache lineage are pinned in [provenance](provenance.json). The completion was one H200 job on Nicole's personal GPU resource, scheduler exit0 and69seconds. Total exposure is60 epochs,4,260 updates and8,654,640 examples; the new segment adds35 epochs,2,485 updates and5,048,540 examples. The final learning rate reaches3e-5. No2018–2019 score, original validation or test outcomes were opened.

## What the curves establish

Between epochs25 and60, fit MAE decreases0.785614bp while selection MAE increases0.066691bp. Continued fit improvement with poorer later-period performance is consistent with overfitting to the fit period. There is noise across individual epochs; the claim is about the observed trajectory, not monotonic deterioration at every step.

Over epochs50–60, fit MAE still decreases0.101052bp. Over55–60 it decreases0.046982bp, while selection MAE decreases0.001884bp but remains worse than epoch25. The loss has therefore **not been certified converged**. This experiment resolves the bounded late-rate diagnostic and shows that simply extending this optimizer trajectory does not produce a better selected forecast.

Only10 of2,485 added updates had pre-clipping gradient norm above1 (0.4024%). Every recorded objective, norm and learning rate is finite. The verified `best_model` inside the final checkpoint is tensor-identical to the original epoch25 model. The final-epoch model is not substituted for it.

![Training continues improving while selection remains best at epoch25](trajectory.png)

## Interpretation limits and next decision

The selected checkpoint is only0.016625bp (about0.251%) below the training-median selection baseline. Selection has been reused; no independent uncertainty or practical predictive advantage is established. Do not compare epoch60 with the earlier reduced-rate epoch25 as a causal learning-rate contrast: their training exposure differs. Neither these results nor the earlier reader failures prove that text contains no usable information.

Next: generate a distinct DEC event cache and use the selected price weights in the predeclared train-only five-arm reader comparison. Preserve the original171 training documents,20/30-minute supervision and chronology. Do not reuse the old EMB hidden states, select on later validation, or proceed to final confirmation without a valid candidate/cohort.

## Reproduction and records

[Metrics](metrics.json), [full learning curves](learning-curves.json), [added optimizer steps](optimizer-steps.csv), [analyzer](analyze.py), [frozen protocol](../../experiments/calendar-full-schedule-v1/README.md), and [parent comparison](../calendar-lr-continuation-v1/summary.md). Run the analyzer with private parent/final checkpoints and the matched baseline JSON; it verifies checkpoint hashes, all60 complete epochs, exact parent curves, each added update/exposure and the original rate schedule before exporting these aggregates. Private checkpoints and predictions are excluded. W&B contains an offline posthoc copy of the saved trajectory; online synchronization is still pending.
