# Training-only lexical return reference

Completed CPU analysis by Nicole on the 171 training documents of `FED-PX6TX-ALL-CAL-REL5-EMB-v1`, using the three existing expanding date-grouped, support-purged folds. `TrainMedian`, `none+PriceFeatures~none~Ridge` (PriceMetadata), and the fixed price/metadata plus TF-IDF Ridge reference use inverse-instant document weights. PriceMetadata and text columns each use fit-only weighted standardization; TF-IDF vocabulary fits only each fold's fit-side `model_text`.

| Reference | Selected alpha | Pooled training-fold 20/30-minute MAE (bp) |
|---|---:|---:|
| TrainMedian | — | 15.879411 |
| PriceMetadata | 10000 | 15.630001 |
| PriceMetadata + TF-IDF | 10000 | 16.713815 |
| PriceMetadata + Qwen full (historical) | 10000 | 16.847618 |
| PriceMetadata + Qwen change (historical) | 10000 | 15.765693 |

The TF-IDF reference scores 1.083814 bp higher than PriceMetadata and 0.133802 bp lower than the historical Qwen full reference on these same training folds. Both Qwen rows are historical raw-content-v1 training-fold results, not new fits; the same cross-validation folds selected their alpha, so they are not independent comparisons. All values are development results after selection on these folds; their differences are not independent estimates, causal text effects, or evidence that text has no value. No new validation or test score was calculated.

![Pooled training-fold errors of the fixed lexical and historical Qwen references.](figure.png)

All fixed alpha/fold and horizon scores appear in [metrics](metrics.json); the selected alpha is 10000, the upper edge of the fixed 1/100/10000 grid. The fold and purge audit exactly matches the historical record, and every TrainMedian and PriceMetadata fold/horizon/pooled MAE matches within 1e-9 bp. Runtime was 2.06 seconds for the controlled analysis, under the 180-CPU-second limit; four threads were allowed. [Provenance](provenance.json) records execution source hashes and inputs.

TF-IDF uses word unigrams/bigrams, `min_df=2`, maximum 2,000 features and scikit-learn's default token pattern `(?u)\b\w\w+\b`. It cannot preserve negative signs or decimal numbers as complete numerical values and is a lexical reference, not a numerical-understanding model. Ridge fits weighted squared error, while selection uses MAE; small folds, selected hyperparameters, source/timing scope, and linear representations limit inference.

An independent recomputation reproduced every metric exactly apart from runtime. The original execution used its recorded source hashes; the recomputation ran with repository HEAD `4c7e2548ec713ef89f6b8d3d0eb6cc62c70030d9`, whose committed helper differs only by removal of a trailing blank line. The lexical runner itself was still uncommitted and is identified by its exact source hash; its source is included with this integration. Both attempts and hashes are recorded in provenance.
