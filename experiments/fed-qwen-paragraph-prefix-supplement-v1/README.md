# Same-cohort single-pass First2048 supplement

Status: prepared for review; no real-data fit in this supplement yet. This is a
finite post-result follow-through to the four-arm
[paragraph comparison](../../results/fed-qwen-paragraph-comparison-v1/summary.md).
The supplement was specified after those results were seen; it is not a
preregistered comparison. Its purpose is to evaluate the existing single-pass
First2048 Qwen representation on the identical 170-document training cohort,
not to replace or revise the already reported four-arm experiment.

Read the existing corrected `model-default-v2` Qwen `first2048_embeddings`:
one model call on up to the first 2,048 continuous Qwen content-token IDs,
with the verified terminal marker. This differs from the prior experiment's
`ParagraphPrefix2048`, which separately encodes chunks along paragraph
boundaries and then pools. Match original EMB prices, 12 past-only features,
metadata, original token-length and prior-availability features, and release
instant weights. Construct the original three chronological support-purged
folds before excluding the one unknown paragraph-boundary document, giving
42/42, 84/45 and 129/41 fit/development documents; compare exact IDs, weights
and training/scoring targets to the saved original receipts. Use the same
fit-only weighted StandardScaler, LSQR tolerances/certificates, alpha grid
1/100/10000 and larger-alpha tie rule. Assert that all shared-feature scaler
parameters match the original paragraph run. Execute exactly nine fits for the
new arm; do not refit any of the original four arms.

The three folds both select alpha and report scores, and have already been
repeatedly inspected; any outcome is an exploratory, selection-biased
supplement, not independent confirmation. Full paragraphs and single-pass
prefix change content coverage as well as segmentation, so even a matched
contrast is a representation-package comparison. Source text completeness,
release-time version and original PDF layout remain unresolved. No original
validation or test data are opened.

```
python -m scripts.compare_fed_qwen_paragraph_prefix_supplement \
  --price-cache EMB_TRAIN_CACHE --qwen-cache CORRECTED_TRAIN_CACHE \
  --text-dir TRAIN_TEXT_DIR --paragraph-cache PARAGRAPH_TRAIN_CACHE \
  --original-results ORIGINAL_PUBLIC_RESULTS --original-private ORIGINAL_PRIVATE_RECEIPTS \
  --original-metrics-sha256 METRICS_SHA --original-provenance-sha256 PROVENANCE_SHA \
  --out NEW_PUBLIC_OUTPUT --private-out NEW_PRIVATE_OUTPUT
```

Both original public receipts must be explicitly pinned; the original private
prediction/scaler hashes are checked against the pinned provenance. Input price,
text, paragraph and corrected Qwen train caches have fixed source hashes. Per-row
OOF predictions, truths, event IDs and scaler values remain private.
