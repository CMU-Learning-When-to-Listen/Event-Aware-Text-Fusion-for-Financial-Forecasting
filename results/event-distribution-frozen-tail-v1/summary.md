# Frozen event-tail comparison on internal development

Two joint-foundation runs completed 200 passes and 800 updates each. Both use the same 114 event-fit documents and 57 repeatedly exposed inner-development documents as the earlier adapted-tail runs. The copied event tail and price foundation were frozen; only 56,851 new parameters trained. This is an exploratory comparison, not independent validation.

| Event tail | Input | Selected pass | Inner 20/30 MAE (bp) |
|---|---|---:|---:|
| Frozen | Metadata | 80 | 13.657 |
| Frozen | Text | 60 | 13.779 |
| Adapted | Metadata | 20 | 13.619 |
| Adapted | Text | 20 | 13.621 |

The metric averages 20- and 30-minute absolute errors, with equal weight per release instant. Every selected checkpoint was chosen on this same inner-development set, so the table is selection-biased. The selected passes differ between runs; the comparisons do not isolate a fixed-duration causal effect.

| Candidate vs reference | Gain (bp) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---:|---:|
| Frozen Text vs Metadata | -0.123 | [-0.635, +0.326] | [-0.590, +0.312] |
| Adapted Text vs Metadata | -0.003 | [-0.256, +0.222] | [-0.195, +0.181] |
| Frozen vs adapted Metadata | -0.038 | [-1.251, +1.399] | [-1.215, +1.400] |
| Frozen vs adapted Text | -0.158 | [-1.416, +1.195] | [-1.313, +1.189] |

Positive gain favors the candidate in the first column. The frozen-tail Text point estimate is worse than Metadata; all four comparisons have 5- and 10-date intervals crossing zero. These are 2,000 circular date-block percentile resamples, with no multiple-comparison adjustment. They should not be interpreted as proof of no language information, tail irrelevance, or generalization.

The two new runs used the same foundation, event input pins, optimizer recipe, and corresponding initial tensors as the original adapted runs. The 396,544-parameter copied tail and immutable price foundation retained matching initial, final and selected-state tensor hashes; 56,851 parameters remained trainable. The selected-checkpoint CUDA reload was reported to have zero prediction difference; this analysis verifies the saved receipt and predictions without rerunning inference.

The analyzer verifies remote-to-local file hashes, identities, exposures, complete traces, frozen tensors, saved 57-row alignment and selected MAE before recomputing paired intervals. [Metrics](metrics.json) include the complete frozen-run train and development traces; [provenance](provenance.json) retains source, input, checkpoint and prediction fingerprints. No 149-document development outcomes or test inputs were opened.
