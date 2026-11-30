# Frozen Qwen token coverage extraction

**November 29 input-policy qualification:** the historical Qwen cache uses custom `raw-content-v1` framing without the pinned tokenizer default terminal marker. The numeric results below remain the observed results for that custom protocol. They do not evaluate the corrected model-default cache; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md) and [corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md). No corrected market result is available yet.


Nicole's feature extraction run completed successfully: 171 training and 149 validation documents, 935,946 Qwen tokens across 1,089 chunks, with zero lost tokens and zero nonfinite embedding values. Each chunk embedding has 1,024 dimensions. No test inputs were opened.

| Split | Documents | Full tokens | Chunks | Maximum document tokens |
| --- | ---: | ---: | ---: | ---: |
| Train | 171 | 502,691 | 579 | 16,838 |
| Validation | 149 | 433,255 | 510 | 30,160 |

The frozen [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` was encoded offline in BF16, batch 8, using left padding, last nonpadding token pooling and float32 L2 normalization. The source commit was `9f1fa9be81769be177afcf5cd86790eacb1be2a4`. The scheduler reports F/0 and 50 seconds wall time; all three collected artifact SHA256 values matched their remote manifest.

Chunks are continuous nonoverlapping blocks of up to 1,024 tokenizer IDs, with complete document coverage and no special tokens. They are not original paragraphs. Separate first-2,048-Qwen-token document embeddings were saved privately; these prefixes need not match the content of 2,048 Llama tokens. Two previously documented incomplete training statements remain excluded.

This establishes successful feature extraction and token accounting only. Semantic quality and forecasting accuracy were not measured. Modern pretrained weights may contain later historical knowledge; input timestamps do not remove that limitation. No forecaster was trained in this run. Raw text, token IDs and NPZ vectors are excluded from this public result pack.

See [metrics](metrics.json) for exact per-split percentiles and [provenance](provenance.json) for source, scheduler and artifact checksums.
