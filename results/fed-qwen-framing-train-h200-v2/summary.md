# Matched Qwen framing on the actual training documents

Both encodings and the following CPU probes completed successfully. Correcting
the input framing substantially changes the representations; category results
are mixed and do not establish better semantic quality or return forecasts.
No market outcomes or original validation/test texts were opened.

| Training-period category probe | Raw accuracy | Default accuracy | Raw macro F1 | Default macro F1 |
|---|---:|---:|---:|---:|
| First 2,048 content tokens | 77.6% | 81.6% | 60.58% | 62.03% |
| Full content, token-weighted chunk pooling | 80.8% | 82.0% | 62.99% | 59.95% |
| Majority / fixed TF-IDF reference | 37.6% | 37.6% | 10.93% | 10.93% |

![Paired vector similarity and category diagnostics](figure.png)

The full-content probe's higher accuracy accompanies **lower macro F1**. It is
therefore inappropriate to report a uniform improvement or choose a forecasting
representation from accuracy alone. The prefix/full comparison also changes
content coverage; only raw/default within a row isolates input framing.

## What ran and what was verified

The same ten pinned model files, 171 original-training documents, BF16 H200
environment, batch8 and 1,024-content-token chunks were used for both policies.
The default policy appends token151643 and pools its last nonpadding state; raw
content pools the last content token. Both normalize vectors in float32.
There are579 matched chunks. Content counts, event order and chunk offsets are
identical, with zero reported token loss within the frozen `model_text` inputs.
Mean raw/default cosine is0.442839 for chunks and0.564274 for first2048 vectors.
The nearest-neighbor identity among document prefixes agrees for41.52% of cases.
These are representation differences, not accuracy gains.

The GPU job finished with exit0 in74seconds; its timed runner took71.878seconds.
The dependent CPU job finished with exit0 in33seconds. The fixed category probe
uses three chronological original-training folds, alpha100, fit-only scaling
and vocabulary, and inverse-document-count-per-release-instant weights. Its
pooled development predictions cover129 documents and125 release instants.
All five categories are retained in macro F1, including types absent from a
particular fit fold. Both category reports were independently recomputed from
the saved predictions and training metadata; all reported metrics matched.

The [metrics](metrics.json), [environment and hashes](provenance.json),
[raw aggregate](raw-content-v1-aggregate.json) and
[default aggregate](model-default-v2-aggregate.json) provide the result evidence.
The [runner](../../scripts/run_qwen_train_framing.py),
[fixed probe](../../scripts/audit_fed_text_semantics.py) and [protocol](../../experiments/fed-qwen-model-default-v2/README.md)
define execution. `analyze.py` recomputes this pack from the private artifacts;
`plot.py` rebuilds the figure from public metrics.

## Limits and next decision

The category task distinguishes document types, not monetary surprise or market
direction. Source completeness/timing and the modern encoder's historical
knowledge remain limitations. The fixed `model_text` inputs can omit original
source material even though no additional encoding tokens were dropped here.
No uncertainty interval or broad semantic superiority is claimed.

The corrected training cache is now available for a matched **training-only**
reader comparison using the existing price checkpoint and locked chronology.
This extraction does not complete the final text-value or confirmation gates.
W&B logging is saved offline on persistent compute storage; an authenticated
online synchronization is pending and is not represented as a completed upload.
