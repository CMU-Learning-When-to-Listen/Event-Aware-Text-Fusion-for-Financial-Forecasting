# Literal-paragraph readers on the selected DEC reference

The fixed original-training comparison did not select a nonzero text correction. On 114 fit and 56 inner-development documents, both text readers and their matched metadata partners selected zero updates; PriceOnly selected 125. This is a bounded negative result on the same events used to select checkpoints, not independent confirmation or proof that language contains no information.

| Arm | Parameters | Selected updates | Completed updates | Selected development MAE (bp) |
|---|---:|---:|---:|---:|
| PriceOnly | 4,161 | 125 | 375 | 13.504908 |
| MLP-Metadata | 38,465 | 0 | 250 | 13.581364 |
| MLP-Text | 38,465 | 0 | 250 | 13.581364 |
| Attn-Metadata | 224,449 | 0 | 250 | 13.581364 |
| Attn-Text | 224,449 | 0 | 250 | 13.581364 |

All arms use the same selected epoch-25 DEC foundation, original CPU-FP32 cached price states, 114/56 physical-support-purged chronological split, and fixed original reader recipe. The split is the original 114/57 assignment intersected with 170 documents having recoverable builder-normalized paragraphs; the one unknown-boundary document was in development. Both nearest-prior rules had zero changed retained donors. Metadata-only partners retain the same slots, availability masks, age, order and metadata while replacing semantic vectors with zero.

MLP uses the content-token-weighted full-paragraph pool; attention uses the 5,359 ordered full paragraph vectors. The 61 separately encoded prefix-partial vectors are excluded. Metadata keeps original continuous-token length. The old 171-document chunk-reader pilot uses a different membership and representation; this result does not isolate a causal segmentation effect.

MLP-Text fitting MAE fell from 27.036 to 12.429 bp, while its final development MAE was 21.962 bp. Attn-Text fitting MAE fell from 27.036 to 5.522 bp, with final development MAE 15.062 bp. These final states were not selected. The earliest minimum among evaluated 25-update checkpoints, including zero, determines each selected update; unmeasured intermediate updates were not evaluated.

The four selected text/metadata predictions are elementwise identical because all four selected the zero-correction initialization. Their text-versus-metadata gains and intervals are therefore exactly zero **by construction**, not evidence of zero uncertainty about language value.

Relative to the selected PriceOnly reader, either text path has gain -0.076456 bp (positive favors text); the 5-date interval is [-1.365, +0.889] and the 10-date interval is [-1.339, +0.789]. Intervals use 2,000 circular date-block resamples without multiple-comparison correction, and the same 56 documents were used for selection. The small PriceOnly improvement is not independently established.

Both fit and verification used CPU FP32 with the original reader initialization. A separate CPU reload reproduced all five selected predictions exactly, confirmed the original initial tensors and metadata/slot/age/order pairing, and found finite recorded gradient norms. Source, input, state and checkpoint hashes are in [provenance](provenance.json); full fitting and selection traces are in [metrics](metrics.json). Reported table MAE was independently recomputed in float64 from saved FP32 predictions and may differ from training-time FP32 metrics by rounding.

These are normalized paragraphs preserved by the prior builder, not a guarantee of original PDF layout, complete appendix coverage or decision-time source bytes. Modern encoder vintage, inferred bar clock and repeated historical development exposure remain limitations. No 149-document development outcome, original test, final refit or post-selection model comparison was run.
