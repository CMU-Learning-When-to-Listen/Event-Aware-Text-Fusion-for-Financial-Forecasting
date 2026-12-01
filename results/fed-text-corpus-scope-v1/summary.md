# Stored Fed text corpus: scope and evidence coverage

**D01 remains partial.** This audit covers all 320 stored documents used by the current cohort: 171 original-training and 149 previously exposed development documents. It checks existing text, Qwen cache metadata and evidence ledgers; it opens no return labels, runs no model and retrieves no new source pages. All stored source and model-text SHA-256 values matched their contents; all 320 event IDs and fingerprints matched the existing merged evidence ledger.

| Document type | Documents |
|---|---:|
| FOMC statements | 105 |
| FOMC minutes | 38 |
| Fed speeches | 122 |
| Board monetary releases | 43 |
| Fed testimony | 12 |

## Stored text and token scope

| Check | Train | Development | All |
|---|---:|---:|---:|
| Documents | 171 | 149 | 320 |
| Stored source and model text identical | 97 | 51 | 148 |
| Equal after lowercase word normalization | 97 | 52 | 149 |
| Empty model text | 0 | 0 | 0 |
| More than 2,048 content tokens | 62 | 71 | 133 |
| Qwen chunks | 579 | 510 | 1089 |

The 172 unequal source/model strings include 164 recorded web-page extracts paired with released PDFs and 8 PDF-derived texts with header or hyphenation changes. The normalized comparison removes case and punctuation and does not measure semantic equivalence. Across all documents, source text median length is 5500 characters, versus 5257 for model text; the median normalized token-multiset Dice overlap is 0.984. Differences alone establish neither missing useful semantics nor information leakage.

The caches contain 935,946 content tokens in 1,089 chunks, and 937,035 tokens after per-chunk model framing; per-document content-token sums and first-2,048 accounting were checked. The >2,048 count identifies where a first-2,048 view omits later content; the full-chunk representation retains all recorded chunks. No tokenizer or encoder was rerun.

There are no exact or normalized duplicate whole source documents or whole model documents. A blank-line-based repeated-block check found 0 cross-document occurrences out of 435 blocks, but 312 documents have just one such block. Paragraph boundaries were largely not preserved, so this is **not a reliable boilerplate estimate** and says nothing about whether repeated text is useful.

## What the existing evidence covers

The frozen ledger joins all 320 rows and retains these prior classifications: 107 official-record-only; 6 official-record plus later capture; 38 official release record and unmodified PDF; 124 document release line and unmodified PDF; 43 release-line and release-day body capture; and 2 before-cutoff archive. These are the prior audit's distinct evidence rules, not newly certified publication events. The source fingerprint refers to different objects by class, including normalized statement or archived bodies and PDF bytes.

All rows carry a recorded scheduled cutoff; 273 have the ledger's separate release-clock field populated. Field presence does not independently establish actual first-publication time. The ledger reports 12 captures within five minutes whose previously assessed normalized-body fingerprint matches the stored model-text fingerprint. This is evidence about those captured extracts under the prior audit, not proof of exact original full-page bytes or of the first moment of publication. The two before-cutoff-archive classifications also remain separate from a byte-for-byte certification of model text. This pass did not reverify raw archive bytes, and per-row independent first-publication time and exact original bytes by decision time remain unadjudicated here.

A type-and-release-date join found **0 of 320** rows covered by the existing 31 recent-candidate timing audit and **0** by its current-version row audit. Those recent candidates are a different population; their evidence must not be assigned to these historical rows. This bounded join does not disprove the older ledger evidence described above. Source/version scope, historical availability and exact decision-time bytes remain open, so D01 is not complete.

[Aggregates](aggregates.json) include split counts, length distributions, token accounting and source/cache/ledger hashes. The private per-row mapping stores IDs and fingerprints without text and is hash-pinned in the aggregates; no individual rows are published. [Prior original-source readiness](../fed-text-semantics-v1/original-source-readiness.md), [minutes/speech evidence](../fed-spx-minutes-speeches-evidence-v1/README.md), and [recent-source audit](../fed-recent-source-audit-v1/summary.md) describe the earlier evidence and limitations.
