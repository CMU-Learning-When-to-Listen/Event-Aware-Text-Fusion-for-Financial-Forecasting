# Source-structure supplement: lists and tables

Five documents have verified source/model content differences involving structured HTML: three missing lists (eight items) and two omitted tables. The current official HTML blocks were compared with the stored PDF-extracted source, not with archived release-time HTML bytes. The original model texts, embeddings, and completed experiments remain unchanged. These observations do not establish market novelty, predictive value, or a new model result. The machine-readable [aggregate](source-structure-supplement.json) includes identities, source URLs and hashes, per-item overlap and native split membership; private patches retain the actual text for review.

| Document | Verified structure omitted from model text | Membership |
| --- | --- | --- |
| `min_20190130` | Two items on monetary implementation and balance sheet normalization | Original train; native inner-selection 56 |
| `speech_powell20190604a` | Three numbered questions about monetary policy framework review | Later development |
| `speech_quarles20200619a` | Three downside scenarios for economic stress testing | Later development |
| `min_20170201` | Two-row reciprocal currency arrangements table | Original train; native fit 114 |
| `min_20180131` | Same two-row table | Original train; native inner-selection 56 |

The three current HTML lists agree with their stored PDF-extracted texts for all normalized five-grams in each item; item-level recall against model text is at most 0.167. This is an overlap check, not a guarantee that PDF extraction is complete. Both official HTML tables retain row/column relationships consistent with the stored PDF-extracted table. The [Federal Reserve's January 30, 2019 release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20190130c.htm) had already published the balance-sheet statement before the later minutes. No equivalent first-publication conclusion is asserted for the other blocks.

The builder's `model_text_for_pdf` calls `paragraphs(box)`, whose selector iterates only `p` elements. Its check validates selected web paragraphs against the PDF; it does not check whether the PDF contains omitted lists or tables. This explains how the verified omissions can occur, but does not explain every source difference. A new [opt-in structured extractor](../../scripts/fed_content_blocks.py) and [synthetic regression tests](../../tests/test_fed_content_blocks.py) preserve headings, paragraphs, list nesting/order and item identity, and table captions and header/row structure; it is not wired into the historical builder. The helper does not guarantee coverage of arbitrary direct HTML text, images, or release-time availability.

All 124 earlier unresolved low-match documents were processed by normalized matching, not individually adjudicated. Sixty have at least one remaining policy-keyword candidate; the candidate set also contains headings, citations, charts and extraction artifacts. It is neither a verified omission count nor evidence that the audit has resolved every difference. The separately documented 20 SEP omissions, original PDF extraction limitations, time-of-availability uncertainty and non-text figures remain relevant. No task closure is claimed.

The new extractor passed seven structural regression tests and a separate check on all five saved official HTML pages. It recovered all eight reviewed list items after whitespace normalization and both reviewed tables with exact header/row arrays. This verifies the targeted extraction fix, not all page content or historical availability.
