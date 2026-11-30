# Synthetic Qwen input-policy probe

This is a **24-sentence synthetic diagnostic**, not a market forecasting experiment. With the same sentences and frozen `Qwen/Qwen3-Embedding-0.6B` embeddings, the tokenizer's default terminal marker changed the vectors and the scores of two fixed probes. It does not show a market gain or choose a forecasting architecture.

| Held-out template | Legacy magnitude MAE (bp) | Default marker magnitude MAE (bp) | Constant 50 bp MAE (bp) |
|---|---:|---:|---:|
| C (6 sentences) | 11.22 | 6.85 | 16.67 |
| D (6 sentences) | 6.88 | 5.35 | 16.67 |

![Synthetic policy-magnitude error](figure.png)

The figure measures error in **synthetic policy-rate magnitudes**, not market-return MAE. Synthetic direction classification accuracy was 100% on C and D under both policies; this means recognizing the direction described in the generated sentence, not predicting return direction. A constant direction classifier has 50% accuracy on each balanced template. The mean paired embedding Euclidean change was 0.529. These observations are descriptive for this fixed tiny set.

## Frozen design

The [24 sentences](sentences.json) cross four templates A–D, directions up/down, and 25/50/75 basis points. Fit on the 12 A/B sentences; evaluate separately on six C and six D sentences. L2-normalized 1,024-dimensional vectors are multiplied by √1024; `RidgeClassifier(alpha=1)` predicts synthetic direction and `Ridge(alpha=1)` predicts magnitude. The fixed magnitude baseline always predicts 50 bp. No hyperparameter or template selection was performed. Pairwise distances compare sentences within a template, holding direction or magnitude fixed as applicable. See [metrics.json](metrics.json) for aggregate values.

The legacy encoder used a custom no-special-token input and pooled the last content token. The default tokenizer postprocessor appended `151643` to every sentence and pooled that marker with attention mask 1; left padding used the same ID with mask 0. The tokenizer's EOS ID is `151645`, a different token. Both used CPU FP32, four threads, batch size four and last-nonpadding-token pooling followed by L2 normalization. The weights and tokenizer are from `Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`; [provenance.json](provenance.json) records file and original execution-script hashes. The original source commit was not recorded. The separate public recomputation script was written after that execution and was not used for the original inference.

## Recompute from cached vectors

With the original two private `vectors.npz` files available locally and the versions in provenance installed, run from the repository root:

```sh
python scripts/probe_qwen_input_policy.py --legacy-vectors /path/to/legacy/vectors.npz --default-vectors /path/to/default/vectors.npz --out /path/to/new-metrics.json
```

The script checks the exact input hashes and refuses to overwrite the output. Vectors and model weights are not included in this result pack, so this command requires access to the original cached vectors; the pack alone cannot reproduce the inference. The aggregate metrics were independently recomputed from those vectors and matched the original execution exactly. The public script recomputes metrics only; it does not generate embeddings.

This small fixed synthetic set cannot represent real announcements, downstream tasks, or market returns. Correcting framing does not guarantee improved market performance. Any market comparison needs a separately frozen input cohort, train-only selection, matched settings, and its own evaluation; see [the corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md).
