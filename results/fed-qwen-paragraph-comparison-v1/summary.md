# Normalized paragraphs on original-training price/text folds

On the fixed training-period comparison, neither paragraph representation improved the signed-return forecast over price plus metadata. At the selected alpha 10,000, pooled 20/30-minute MAE was **15.5021 bp** for PriceMetadata, **17.1661 bp** for continuous-token full text, **16.8767 bp** for full paragraphs and **17.0368 bp** for the paragraph prefix. Full paragraphs were lower than continuous full text by 0.2894 bp, but that difference reverses in the first fold; it does not establish a reliable text or paragraph benefit.

These are four fixed Ridge arms on `FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1`: three expanding, full-support-purged folds on the original 171-document chronology, intersected with 170 documents whose builder-normalized paragraphs could be recovered. Their fit/development counts are 42/42, 84/45 and 129/41; 128 unique documents contribute out-of-fold predictions. The excluded unknown-boundary document is `testimony_quarles20181114a`. Results cannot be compared numerically to the earlier 171-document/129-OOF comparison as if their samples matched.

| Fixed arm | Alpha 1 | Alpha 100 | Alpha 10,000 |
|---|---:|---:|---:|
| PriceMetadata | 37.2182 | 19.5520 | 15.5021 |
| Continuous full | 48.7238 | 32.1571 | 17.1661 |
| Full paragraph | 56.6877 | 31.4226 | 16.8767 |
| Paragraph prefix 2048 | 59.6779 | 29.7204 | 17.0368 |

![Three training-period folds and pooled MAE for the four fixed arms at selected alpha 10,000.](figure.png)

Each arm uses the same twelve past-only price features, event metadata, original continuous-token length, prior-document availability and gap; only its 1,024-dimensional text representation changes. Fold-local weighted scaling and LSQR Ridge use alpha candidates 1, 100 and 10,000; ties favor larger alpha. All arms selected 10,000 using the same folds whose results are displayed, so these are **selection-biased, previously exposed development scores**, not independent validation. No 149-document development or original test outcomes were opened.

All 36 fold/arm/alpha solver certificates are finite; the largest relative normal-equation residual is 9.81×10⁻⁸. Independent aggregation of saved private fold predictions reproduces the reported metrics within 1.43×10⁻¹⁴ bp and checks the retained scaler and fold ID receipts. [Metrics](metrics.json), [verification](verification.json) and [provenance](provenance.json) contain the aggregate evidence; per-document predictions, targets, IDs and scalers remain private.

The paragraph encoder processed 5,359 builder-normalized paragraphs across 170 original-training documents; it retained 498,395 full-stream content tokens and 189,166 prefix tokens. It used the pinned Qwen3 model-default framing and independently encoded 61 partial prefix chunks. Paragraph boundaries are not certified original PDF layout or proof of historical source availability; `model_text` may omit PDF appendices. Separate paragraph tokenization changes segmentation and can change token IDs, while the prefix also changes coverage, so these comparisons test representation packages rather than an isolated causal effect of paragraph boundaries. Modern encoder vintage, historical information-clock uncertainty and the small repeatedly reused sample remain limitations.
