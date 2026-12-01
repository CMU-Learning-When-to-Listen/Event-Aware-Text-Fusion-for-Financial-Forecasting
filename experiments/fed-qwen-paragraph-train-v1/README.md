# Training-only normalized paragraph representation

Status: protocol and CPU validation only; no encoding or downstream fitting yet.
The eligible cohort is `FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1`, the
original 171-document original-training subset except the one document whose
builder-normalized paragraph boundaries are unknown. The exclusion is fixed
before encoding: `testimony_quarles20181114a`. This does not alter the original
149-document development comparison or authorize its outcomes.

Recover the 170 documents' 5,359 normalized builder paragraphs from pinned
Unicode-character spans; rejoining with literal LF must exactly reproduce each
original `model_text` and SHA. These boundaries are builder-normalized, not
certified original PDF layout or publication-time source bytes. Complete
`model_text` does not prove that all PDF appendices were included.

Use the existing pinned Qwen3-Embedding-0.6B model snapshot, model-default-v2
framing, BF16 and last-nonpadding-token / unit-normalized vector from the
existing corrected encoder. Tokenize each complete paragraph separately without
special tokens; split each paragraph into successive pieces of at most 1,024
content tokens and encode every piece with model-default framing. Weighted
mean over chunk embeddings by content-token counts, then unit-normalize, gives
`FullParagraph`. `ParagraphPrefix2048` uses the first 2,048 content tokens of
that same concatenated paragraph-token stream: reuse full chunks and separately
encode a partial boundary chunk. Tokenizing separate paragraphs can change token
IDs at boundaries relative to continuous text, so this is a representation
package comparison, not an isolated claim about original source layout. Record
all selected IDs, offsets, exact content/framed counts, model/source/map hashes
and vector validity in private outputs; never read validation or test text.

Preflight validates the pinned map, input train file and ten-file model snapshot
without GPU or output. The same command without `--preflight` encodes on one
H200 in a new output directory:

```
python -m scripts.encode_fed_qwen_paragraphs --model-dir MODEL_DIR \
  --text-dir TRAIN_TEXT_DIR --paragraph-map PARAGRAPH_SPANS_JSONL \
  --map-manifest MAP_MANIFEST_JSON --out NEW_OUTPUT_DIR --code-commit COMMIT \
  --preflight
```

A later separately reviewed CPU follow-through may compare `PriceMetadata`,
the existing corrected continuous-1024 `FullToken`, `FullParagraph`, and
`ParagraphPrefix2048` on these same 170 training documents and EMB price inputs.
Use the existing three expanding, support-purged training folds and the fixed
Ridge alpha grid 1/100/10000, fold-only fitting, identical price/metadata and
weights. Any selected CV estimate remains exploratory; it is not an independent
test. No downstream fitting or outcome evaluation is included in this package.
