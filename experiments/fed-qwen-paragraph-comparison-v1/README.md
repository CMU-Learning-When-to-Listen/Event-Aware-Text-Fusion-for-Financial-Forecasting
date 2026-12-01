# Training-only paragraph representation comparison

Status: planned, implementation and synthetic checks only; no real-data fit.
This is a fixed downstream follow-through for
[`fed-qwen-paragraph-train-v1`](../fed-qwen-paragraph-train-v1/README.md).
Use `FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1`, with the unknown-boundary
PDF document excluded before scoring. First create the existing 171-document
three expanding, physical-support-purged training folds, then intersect each
original fit and development membership with the eligible 170; do not repartition
or remove extra purged rows. Report the actual number of out-of-fold documents.

The four fixed arms are PriceMetadata, corrected continuous-1024 FullToken,
FullParagraph and ParagraphPrefix2048. All share the original 12 past-only price
features, metadata categories/time, old continuous-token length and original
previous-document availability/gap. Compute those old features on all 171 before
subsetting, so excluding the unknown-boundary document does not change another
row's prior-document information. The latter three arms append their respective
1024-dimensional Qwen vectors. Per fold fit the original weighted StandardScaler
and LSQR Ridge on fit rows only, using alpha 1, 100, 10000. Minimize pooled
instant-weighted 20/30-minute development MAE; ties select the larger alpha.
Report every fold and alpha, solver certificates and same-alpha differences;
retain fitting/development IDs, scaler means/scales/variances and out-of-fold
predictions privately. No validation or test source is opened.

Selection and evaluation reuse the same previously exposed training-era folds;
these are exploratory, selection-biased estimates, not independent validation.
Paragraph versus continuous-token comparisons change segmentation and possibly
token IDs; prefix versus full also changes coverage. The input paragraph map is
builder-normalized and does not establish original PDF layout or availability.

After review and receipt of the pinned paragraph cache, the CPU-only interface is:

```
python -m scripts.compare_fed_qwen_paragraphs \
  --price-cache PRICE_TRAIN_CACHE --qwen-cache CORRECTED_QWEN_TRAIN_CACHE \
  --text-dir TRAIN_TEXT_DIR --paragraph-cache PARAGRAPH_TRAIN_CACHE \
  --paragraph-sha256 PARAGRAPH_NPZ_SHA256 \
  --paragraph-aggregate-sha256 PARAGRAPH_AGGREGATE_SHA256 \
  --out NEW_PUBLIC_AGGREGATE_DIR --private-out NEW_PRIVATE_OUTPUT_DIR
```

The paragraph audit pins the model snapshot, map, source and output bytes;
reused original price and corrected-Qwen train caches are pinned in code.
