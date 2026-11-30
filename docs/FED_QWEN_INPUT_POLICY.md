# Fed Qwen input policy: corrected cache protocol

This protocol freezes the input framing for a future, distinct corrected cache; it does not authorize an encoding or training run. Use `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, with local artifact hashes recorded in `aggregate.json`. The caller-supplied revision is not independently verified by the encoder. Confirm artifact hashes against the intended pinned files before execution.

Use cache ID `fed-qwen-model-default-v2` in a new output directory; never replace or append to the historical `raw-content-v1` cache. Invoke `scripts/encode_fed_qwen_chunks.py` with `--input-policy model-default-v2`; omitting the flag retains `raw-content-v1` for compatibility. The encoder refuses an existing output directory. Record the command, code revision, script and helper SHA-256, source JSONL and model file hashes, input policy, terminal ID, environment, and output hashes. Do not treat a partial output directory as a completed cache.

For each document, tokenize without special tokens or truncation. Split the complete content ID sequence into continuous nonoverlapping chunks of up to 1,024 content tokens. Separately take the first 2,048 content IDs for the prefix comparison. Apply identical framing to every chunk and prefix: append the tokenizer's default terminal ID `151643`, verified against the local tokenizer postprocessor before encoding. The tokenizer's `eos_token_id` is `151645`, which is not the marker to append. Left-pad batches using ID `151643` and attention mask 0; the terminal marker has mask 1. Pool the last nonpadding hidden state, then L2-normalize in float32. Context checks include the appended marker.

`chunk_token_counts`, `doc_token_counts`, and `first2048_token_counts` count content only; `chunk_model_input_token_counts` and `first2048_model_input_token_counts` include the marker but exclude padding. Preserve document offsets and content-token counts for token-weighted chunk aggregation, and check that chunk content reconstructs every document and that the sum of chunk content counts equals document content counts. The prefix and full-document representations use different amounts of content; their comparison is not a pure framing comparison.

Keep the same frozen source JSONL, event membership, release-time text cutoff, price inputs, labels, splits, and preprocessing for comparisons. Use only predeclared chronological training partitions to select representation, hyperparameters, and stopping; do not use historical validation results to choose the corrected configuration. Preserve the held-out test unopened until the separate evaluation protocol permits it. Evaluate the frozen corrected cache against the historical cache on exactly matched inputs and rows, using identical train-only selection and all other settings fixed. Report the input policy and both cache hashes with every comparison, and distinguish this paired framing comparison from changes to chunking, content, or forecasting architecture. The source hashes, exclusions, and split sizes enforced by the encoder remain authoritative for this cache; verify they match the chosen cohort and cutoff before use.

The 24-sentence synthetic diagnostic establishes neither market prediction gain nor selection of a forecasting architecture. It is a tokenizer and content diagnostic only. Publication-time limitations of the source texts remain unchanged.

## Train-only encoding option

The encoder defaults to `train val`, as before. `--splits train` validates and
encodes only the frozen training JSONL; it does not open validation or test JSONLs.
The output aggregate records hashes only for selected splits. The CUDA and BF16
requirements are unchanged. After verifying the pinned local model-file hashes and
preparing the one-GPU environment, a future train-only invocation is:

```sh
python scripts/encode_fed_qwen_chunks.py \
  --model-dir "$QWEN_MODEL_DIR" \
  --text-dir "$FROZEN_TEXT_DIR" \
  --out "$NEW_PRIVATE_OUTPUT_DIR" \
  --model-revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
  --code-commit "$CODE_COMMIT" \
  --input-policy model-default-v2 --splits train
```

Run from the repository root with an exact 40-character code commit, the frozen
training file in `FROZEN_TEXT_DIR`, and an output path that does not exist. This
option does not itself authorize execution, validate model provenance, or provide
CPU/MPS support. The cache is training-only and cannot stand in for a completed
train/validation cache.
