# Train-only representation diagnostics and past-text differences

Owner Nicole. Completed train-only diagnostic / feature preparation;
[result](../../results/fed-text-semantics-v1/summary.md). Runtime source
`6616900a1ae16b67839fe99f94b84b4b9972f764`. D03/D04 scope remains separate from return prediction.
Uses only171 retained training texts and their completed frozen Qwen vectors.
No validation text, price file or return labels are accepted by this runner.
The reviewed forecast audit fixes the same four metadata date blocks and confirms
that their original-price supports are disjoint; this runner does not rebuild labels.

`scripts/audit_fed_text_semantics.py` performs these fixed checks:

1. Count numeric spans and predefined monetary-policy phrases in stored model
   text, and compare numeric occurrences with stored source text. Counts are
   descriptive; they do not establish that an embedding preserves number meaning.
2. On the same three expanding training-date folds, predict five document types
   with an instant-weighted majority baseline and fixed alpha100 RidgeClassifier
   references using TF-IDF, Qwen first2048 and full token-weighted pooling.
   Lexical vocabulary and weighted Qwen scaling fit each training fold only.
   No hyperparameter selection. Report accuracy, fixed-five-type macroF1 and
   macroF1 restricted to types present in development; show absent fit types.
   If the fit fold contains one class, every reference explicitly falls back
   to majority, rather than claiming a representation was trained successfully.
   Category prediction success is a limited semantic distinction check, not
   evidence of future-return value or retention of monetary-policy surprise.
3. For statements and minutes, choose the nearest same-kind earlier text in
   this available archive. Prior cutoff must precede current cutoff, prior
   market time must precede current market time, and conservative prior cache
   readiness (market+5min) must precede current cutoff. Same-instant texts never
   serve as predecessors. Missing earlier documents remain missing; the archive
   is not an exhaustive history of all public releases.
4. Prepare current-minus-prior TF-IDF and Qwen difference vectors by fold.
   TF-IDF vocabulary fits unique fit documents plus their already-public prior
   documents only. Earlier development texts can serve as prior documents
   when available by the current cutoff, but do not fit the vocabulary. A missing
   predecessor gives a zero delta and has_previous=0, meaning unknown change,
   not unchanged language. No return model is fitted on these differences.

Default execution prepares features and audit only; `--fit-probes` enables the
fixed train-only category probes. Each output directory is new. Save document
pair IDs, full lexical counts, sparse differences and prediction arrays privately;
publish only aggregates, input/source hashes and limitations. Do not call textual
changes monetary surprises unless market expectations are independently observed.

A supplementary `scripts/audit_fed_source_scope.py` compares frozen source/model-text
fields without mutation. It preserves bare numeric table lines and reports
normalization-sensitive counts privately plus aggregate scope evidence. Model-text
token coverage is distinct from coverage of every original PDF appendix.
