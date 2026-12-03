# Qwen preserves category distinctions; source and model-text scopes differ

**November 29 input-policy qualification:** the historical Qwen cache uses custom `raw-content-v1` framing without the pinned tokenizer default terminal marker. The numeric results below remain the observed results for that custom protocol. They do not evaluate the corrected model-default cache; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md) and [corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md). No corrected market result is available yet.


Completed bounded train-only diagnostic, owner Nicole, runtime source
`6616900a1ae16b67839fe99f94b84b4b9972f764`. The frozen Qwen representations
support document-category classification above the majority reference. This
directly demonstrates an accessible distinction in the cached vectors, while
leaving numeric meaning, policy novelty and future-return value unverified.
Strictly past statement/minutes difference features are prepared, without
fitting a return model. No validation text, prices or return targets were opened.

## Category probe

Three expanding training-date folds use the same predeclared blocks as
`fed-text-information-v1`. All vocabulary/scaling fits remain inside each fit
fold; classifier alpha100 is fixed and never tuned. Scoring gives each release
instant total weight1. The pooled forward portions contain129 training documents
at125 instants, from an original171-document training cohort.

| Reference | Accuracy | Macro F1, fixed five categories |
|---|---:|---:|
| Weighted majority | 0.376 | 0.109302 |
| TF-IDF + RidgeClassifier | 0.376 | 0.109302 |
| Qwen first2048 + RidgeClassifier | 0.776 | 0.605784 |
| Qwen full pooled + RidgeClassifier | 0.808 | 0.629931 |

Qwen first/full accuracy is1.0/1.0 in fold1,0.5/0.5 in fold2 and0.8333/0.9286
in fold3. `fed_speech` is absent from fold2 fit; `fed_testimony` is absent from
fold3 fit. Errors on unseen fit categories cannot identify representation
failure. [Metrics](metrics.json) retain class support, both fixed-five-type and
development-present-type macroF1, and every fold result. Fixed alpha100 makes
this a bounded probe, not an optimized classification benchmark. The weak
TF-IDF result under this recipe does not establish that sparse words lack
category information.

![Train-only category accuracy and fixed-five-type macroF1 for majority, TF-IDF and Qwen references; 86 of87 statements and26 of27 minutes have eligible past documents.](category-and-history.png)

## Past-only changes are available for a limited subset

Of114 retained statements/minutes,112 have eligible same-kind earlier documents:
86/87 statements and26/27 minutes. Prior cutoff and market time must be strictly
earlier, and prior market+5min must precede current cutoff. Same-instant texts
are excluded as predecessors. The first available document of each kind has a
zero delta with `has_previous=0`, explicitly indicating unknown change.

Each fold's TF-IDF vocabulary fits unique current fit documents plus their
already-public predecessors. Earlier development documents may become prior
context only after they are public; they never fit vocabulary. Qwen differences
reuse cached prefix/full vectors. Feature caches preserve document IDs, masks
and order privately. Fit/development subset counts are40/40,80/22 and102/12;
with-history counts are38/40,78/22 and100/12. This is preparation for a later
bounded return comparison, not evidence that changes forecast returns. The
archive is incomplete, so these are nearest available predecessors, not
certified nearest releases from the entire public record.

## Source-PDF scope requires a separate check

`load_rows` does not generate model text: it validates and reads the frozen
JSONL fields. Stored `text` and `model_text` are identical for97/171 training
documents (87 statements and10 board releases). The74 remaining documents
use PDF-to-web/body alternatives or PDF header/hyphenation normalization.

Raw numeric-span occurrence matching reports22541 source occurrences absent
from `model_text`. A conservative formatting audit applies Unicode normalization,
line-end word joining, removal of explicit page labels/footer/underscore lines,
decimal spacing and percent/value canonicalization; bare numeric table-cell
lines remain. The unmatched count is still22297:20045 in27 minutes and2252
in46 speeches. Counts measure textual differences, not meaningful numbers lost.

Private context samples from three stored PDF-derived minutes text fields show
substantive scope differences (no new PDF extraction was performed):
economic-projection appendices, figures and tables extend beyond the HTML/body
version used as `model_text`. For December2018, source/model lengths are105146/
56282 characters, mentions of “economic projections”24/1, “figure”28/0 and
“median”46/3. Similar appendix patterns occur in September2015 and June2012.
Page numbers and layout contribute, but they do not explain the entire scope
difference. The earlier complete-token encoding result applies to frozen
`model_text`, not every original PDF page, table or appendix.

These appendices may have been public before the minutes release. This audit
does not establish omitted *new* information at the forecast decision time.
Before expanding source content, verify its original release/version, availability
and novelty; adding older repeated projections is not automatically more useful.
No source text, frozen model text or embeddings were modified or reencoded.

## Original training-source readiness

A bounded November 30 join uniquely matches all 171 used training rows to the existing evidence ledger, with matching recorded fingerprints. The ledger retains document and evidence URLs and release times for all 171. Those fields are recorded evidence, not a new check of link availability or release-time version identity. The [inventory](original-source-readiness.md) details source types, omitted sections, and remaining checks. D01 remains partial.

## Verification and next decision

Four boundary tests passed before runtime; a supplementary normalization test
also passes (five total). Checks cover same-instant/not-yet-ready predecessors,
missing-history masks, vocabulary fitting, explicit source-number comparison,
single-class handling and preserving numeric table lines. Saved category scores
recompute exactly. The supplementary scope analyzer initially rejected multi-dot
section/date strings as decimals, then preserved those strings lexically and
completed in a new output directory. [Provenance](provenance.json) records the
failure, source hashes and private artifact checksums. Public files contain
aggregates only; private context quotations and document pair lists remain local.

Qwen category accessibility weakens a blanket “all semantic information was
destroyed” explanation. It does not establish retention of numerical policy
meaning. Continue with a predeclared novelty/price+metadata comparison after the
price representation is selected, and keep source-scope questions explicit.
