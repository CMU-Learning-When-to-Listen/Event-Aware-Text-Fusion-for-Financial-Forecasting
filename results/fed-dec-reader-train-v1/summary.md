# Selected DEC price reference: train-only joint reader result

**The new matched price representation still did not yield a selected text correction.** A small price-only calibration head selected125 updates and modestly improved the original-training development score. Both text heads selected zero updates, despite much lower fitting errors after training. This is a completed development comparison, not an independent finding that text has no information.

## Fixed comparison

All five arms use the same selected epoch25 price weights from the completed60-epoch trajectory, newly constructed DEC histories, corrected Qwen `model-default-v2` token chunks and20/30-minute cumulative-return targets. The cohort contains171 original-training documents:114 fit documents on110 dates and57 development documents on55 dates. Full price support is disjoint across the inner split. No original validation or test is opened, and no final refit is performed.

| Arm | Parameters | Selected updates | Completed updates | Selected development MAE (bp) |
|---|---:|---:|---:|---:|
| PriceOnly | 4,161 | 125 | 375 | 13.823500 |
| MLP-Metadata | 38,465 | 0 | 250 | 13.886058 |
| MLP-Text | 38,465 | 0 | 250 | 13.886058 |
| Attn-Metadata | 224,449 | 0 | 250 | 13.886058 |
| Attn-Text | 224,449 | 0 | 250 | 13.886058 |

Selection is the earliest minimum among evaluated checkpoints, including update0. Checkpoints are evaluated every25 full-batch updates; unmeasured intermediate states are not claimed to have failed. Each update covers the entire114-document fit set. The completed comparison used a CPU job, exit0,23seconds, after a separate34-second input audit. No new GPU allocation was required for these frozen-state heads.

## What improved, and what did not

The frozen price reference has development MAE13.886058bp. PriceOnly lowers it to13.823500bp, compared with13.910106 for Persistence and13.867715 for the dense-price-fit median. These are small descriptive improvements on the same development events used to select stopping. They do not establish an independent forecasting advantage.

For MLP-Text, fitting MAE falls from27.036386 to11.924051bp by update250, while development MAE at that final update is20.923893bp. For Attn-Text, fitting MAE falls to9.616457bp while final development MAE is17.815105bp. Both retain the zero-correction checkpoint. More fitting capacity and a functioning gradient path therefore do not, in this comparison, translate to better later-event predictions.

The selected text forecasts are elementwise identical to their respective metadata forecasts. Their paired gain and bootstrap interval are exactly zero **because the same zero-correction predictor was selected**, not because the study measured the general information value of text with zero uncertainty. Relative to PriceOnly, the selected text forecast gain is−0.062557bp; its exploratory10-date-block interval is[−1.292471,0.804598]bp. Stopping was chosen on these events, and the sample is small: this interval is conditional descriptive evidence, not independent confirmation.

![Fitting improves while later-event text prediction does not](learning-curves.png)

## Input and weight checks

The builder retains every original training event in the same order, with identical origins, cutoffs and20/30 targets. Independent comparison also checks all six targets: maximum numerical discrepancy1.42e-14bp. Shared historical observations match after the correct price rebasing, within1.53e-5bp in stored FP32 histories. All shared elapsed-time offsets agree exactly. Three histories cross the previous session boundary; their actual elapsed gap is preserved rather than replaced with a fictitious five-minute interval.

The price loader accepts only the pinned full60 checkpoint and native manifest, checks the complete status and original fit/select chronology, and loads `best_model` at25. The original final-epoch model is not used. The new cache includes the final price bar available at the decision; old EMB hidden states are not reused. The Qwen cache has579 contiguous token chunks, not guaranteed linguistic paragraphs, with no token loss in the audited training encoding.

A separate CPU replay reloaded all five selected heads, regenerated their price states and recomputed their development predictions. Every prediction was exactly equal to the saved artifact; see [replay verification](selected-replay.json).

## Decision and limitations

Do not unfreeze more layers or run content interventions on these zero-correction text heads merely to obtain more experiments. Retain the result and move effort to the remaining information/content and confirmation-data checks. If a later nonzero text candidate is justified, it requires the existing frozen final-selection and independent-confirmation protocol.

The change from historical EMB reader results to this DEC experiment also changes price weights and clock, so it is a package comparison. Within this run, the price inputs and targets are fixed across arms. The small event sample, repeated development exposure, inferred vendor clock, historical text-version assumptions and modern encoder vintage remain limitations. The main signed-return/text hypothesis is still unestablished.

[Metrics](metrics.json), [learning curves](learning-curves.json), [provenance](provenance.json), [analyzer](analyze.py) and [frozen protocol](../../experiments/fed-dec-reader-train-v1/README.md). Selected weights and paired per-event predictions are retained privately; only aggregates are published.

Reproduce the aggregate analysis with the preserved private run, original training JSONL and native price manifest:

```sh
python results/fed-dec-reader-train-v1/analyze.py --run-dir "$PRIVATE_READER_OUT" --train-jsonl "$TEXT_DIR/train.jsonl" --price-manifest "$NATIVE_PRICE_MANIFEST" --out "$NEW_AGGREGATE_OUT"
```

The output directory must be new. The analyzer checks text/manifest fingerprints, selected states and paired saved predictions before computing descriptive date-block intervals. Source scans and model weights remain private.
