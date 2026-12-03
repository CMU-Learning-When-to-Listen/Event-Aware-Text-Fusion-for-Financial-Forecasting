# Event distribution fusion: internal selection

**Final evaluation on the 149-document cohort is pending.** The four runs below use an internal 57-document event-development set to select checkpoints. They do not establish whether text improves forecasting on an independent cohort.

| Foundation | Event input | Initial select MAE (bp) | Selected pass | Selected select MAE (bp) | Pass 200 select MAE (bp) | Updates |
|---|---|---:|---:|---:|---:|---:|
| Joint | Metadata | 13.859 | 20 | 13.619 | 17.336 | 800 |
| Joint | Text | 13.859 | 20 | 13.621 | 17.636 | 800 |
| Detached | Metadata | 13.987 | 30 | 13.518 | 14.671 | 800 |
| Detached | Text | 13.987 | 40 | 13.536 | 16.389 | 800 |

The metric gives equal weight to the 20- and 30-minute median absolute errors, with release-instant weights. Each arm selects the earliest lowest development MAE among passes 0, 10, …, 200. Fit MAE was first logged at pass 10; the initial value in the table is selection-set MAE. The selection curves worsen after their minima, while fit error continues to decline. This pattern is descriptive and motivates retaining the selected checkpoint rather than interpreting the final training pass as the selected model.

Within each foundation, the two event arms begin from identical checkpoint tensors and have identical initial predictions. Using the saved selected predictions on the same 57 documents, the paired text-minus-metadata *gain* is −0.0026 bp for joint and −0.0179 bp for detached; positive gain would favor text. Circular date-block bootstrap intervals are:

| Foundation | 5-date 95% interval (bp) | 10-date 95% interval (bp) |
|---|---:|---:|
| Joint | [−0.256, 0.222] | [−0.195, 0.181] |
| Detached | [−1.510, 1.722] | [−1.263, 1.340] |

These intervals use 2,000 resamples of 55 release dates and are **exploratory**: each checkpoint was chosen on these same outcomes, and no multiplicity adjustment is applied. They should not be read as an unbiased estimate of a text effect or as evidence of a reliable gain. Cross-foundation differences are also descriptive; the two foundations follow different auxiliary-gradient rules and are not interchangeable checkpoints.

Both foundations trained for 60 epochs on dense price data. The selected joint and detached foundation checkpoints occurred at epochs 9 and 19, respectively, using the earliest minimum six-horizon selection MAE. Their different fit and selection levels are visible in the figure, but the two samples and objectives differ and their magnitudes should not be compared as an estimate of generalization performance.

The event runs used 114 fit and 57 internal development documents; each completed 200 passes and 800 updates. The price backbone remained frozen. Selected predictions independently reproduce the reported weighted MAE, while the original run reports exact replay after restoring each chosen state. Source, data, checkpoint and prediction fingerprints are retained in the aggregate JSON files. No separate validation or test outcomes were opened for these selection results.
