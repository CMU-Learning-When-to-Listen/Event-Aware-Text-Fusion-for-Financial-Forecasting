# Explicit target-rate content probe

**The fixed embedding probes did not recover later explicit target-rate values as accurately as the previous public parsed target.** This is a narrow numeric-content test, not a market forecasting result.

This bounded CPU diagnostic used 71 explicit-action FOMC statements from the 171 original-training documents, with 60 before 2018 for fitting and 11 later statements for development. Sixteen other statements abstained under the fixed rule. The endpoint is the mean absolute error of the lower and upper target-rate bounds, in percentage points. These development statements are not independent confirmation.

| Fixed method | Mean bound MAE (percentage points) |
| --- | ---: |
| Fit-period median | 1.8864 |
| Previous available labeled statement | 0.0909 |
| Ridge, raw-content-v1 full-document embedding | 0.6607 |
| Ridge, model-default-v2 full-document embedding | 1.0779 |

![Fixed numeric-content probe results](figure.png)

The prior-statement control uses the extracted target labels of earlier available statements, including earlier development statements. It is not an embedding. A direct label-derived oracle has zero error by construction. The regressions use fit-only standardized full-document vectors, fixed alpha 100 and a deterministic SVD solution; normalized normal-equation residuals were below 1.5e-15. Nine sampled clauses and mixed-number conversions were checked privately.

Ten of the 11 development ranges were absent as exact ranges in the fit period. Rate levels are strongly confounded with era, and the later period has no lower-action examples. These results neither establish the absence of encoded numeric information nor measure monetary surprise or market-return predictability. No price outcomes, validation, or test data were opened. Aggregate metrics and provenance are alongside this summary. The preliminary LSQR execution, private labels, samples and paired predictions are retained outside the repository.

An independent rerun reproduced the labels exactly and metrics within2.3e-16 percentage points. This motivates a separately frozen direct parsed-content return comparison; it does not justify selecting a text policy by this tiny tail sample.

Reproduce with `run.py --text-dir ... --raw-cache ... --default-cache ... --private-out ... --out ...`; both output directories must be new. Run `plot.py` on the aggregate metrics. No raw label, clause, donor or per-event prediction files are included here.
