# Same-cohort single-pass First2048 supplement

The existing single-pass First2048 Qwen reference scored **17.3127 bp** weighted 20/30-minute MAE on the same 128 original-training out-of-fold events where the full-paragraph reference scored **16.8767 bp**. Both remained worse than the matched PriceMetadata reference at **15.5021 bp**. This is a post-result supplement specified after the original four-arm comparison was observed; it does not establish an independent text advantage.

| Matched arm | Selected alpha | Pooled MAE (bp) |
|---|---:|---:|
| PriceMetadata | 10,000 | 15.5021 |
| Continuous full | 10,000 | 17.1661 |
| Full paragraph | 10,000 | 16.8767 |
| Paragraph prefix 2048 | 10,000 | 17.0368 |
| Single-pass First2048, supplement | 10,000 | 17.3127 |

![Five matched training-fold references at their selected alpha, including the post-result single-pass prefix supplement.](figure.png)

The supplement uses the existing corrected Qwen `first2048_embeddings`, produced by a single model call on up to the first 2,048 continuous content tokens. Full paragraphs instead tokenize and encode builder-normalized paragraphs separately and pool their chunk vectors. The full-paragraph pooled error was 0.4360 bp lower than single-pass First2048, but full paragraphs were worse in the first fold: the respective fold MAEs are 23.3839 versus 22.9418, 13.0493 versus 14.2738, and 14.2903 versus 14.7965 bp. Coverage, tokenization and pooling differ, so this is a representation-package comparison, not an isolated effect of truncation or paragraph boundaries.

Both references use the same 170 eligible original-training documents and the original three support-purged folds intersected with that cohort; fit/development counts are 42/42, 84/45 and 129/41. Shared price, metadata and availability inputs, release-instant weights, alpha grid 1/100/10000, LSQR solver and selection rule are unchanged. Only the single-pass prefix arm was fitted here; the original four arms were not refitted. Each arm selects alpha on the same folds whose scores are reported, and the new arm was added after the original outcomes; these are selection-biased, repeatedly exposed development results.

All nine solver certificates are finite; maximum relative normal-equation residual is 1.05×10⁻⁷. Independent reconstruction of saved OOF metrics agrees within 3.56×10⁻¹⁵ bp and verifies exact shared fold IDs, outcomes, release instants, weights and common-feature scaler values. See [metrics](metrics.json), [verification](verification.json), [provenance](provenance.json), and the unchanged [original comparison](../fed-qwen-paragraph-comparison-v1/summary.md). Private per-document predictions, outcomes and scalers remain private. No original 149-document development or test cohort was opened.

These recovered paragraphs are builder-normalized rather than certified original PDF layout or release-time source bytes, and `model_text` may omit PDF appendices. Encoder vintage, historical information-clock assumptions and the small repeatedly reused event sample remain limitations; no independent confirmation or general absence of text information follows.
