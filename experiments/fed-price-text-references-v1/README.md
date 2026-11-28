# Direct price/metadata and frozen-text references on identical Fed events

Owner Nicole. Completed fixed reference fit and reused-validation evaluation. This bounded CPU experiment completes the
missing D05 direct price+metadata reference and tests D04 cached text changes.
It is independent of supervised price-backbone training, which remains pending.

Use exact171/149 documents of `FED-PX6TX-ALL-CAL-REL5-EMB-v1`, the corrected
35bar histories, and20/30minute endpoints already checked against legacy labels.
Construct physical support with exact integer minute offsets in UTC; group dates
and purge full42bar support in the same three expanding training folds. No test
input. Hash-verified price/Qwen caches and frozen JSONL preserve membership.

Fixed candidates: TrainMedian; MetadataAvailability; PriceMetadata;
PriceMetadataFull; PriceMetadataDelta. Nonconstant references share category,
weekday, release-hour sine/cosine, log token count, previous-document availability
and log gap-days. Price adds12 fixed past summaries: five close changes,
35bar range/mean bar range, five-minute-pair RMS, log maximum time gap,
last-observation age, session-gap flag and six-bar range. No price targets enter
features. Full adds1024d token-weighted Qwen pooling. Delta adds current-minus-
strictly-past same-kind statement/minute embedding, zero plus the shared metadata
mask when unavailable. Cached predecessors need not be consecutive public releases;
this is textual change, not measured monetary surprise.

All encoders/categories/scalers fit on each fold's fit rows only. Ridge squared
loss uses instant weights, alpha1/100/10000, lsqr/tol1e-8/max_iter10000. Select one
alpha per family using pooled instant-weighted mean20/30minute MAE over the three
training folds, ties larger alpha. No new search after observing validation.
Audit input/fold/config bytes first; full execution requires its reviewed SHA256.

Fit final candidates on171 train documents and score149 reused validation rows
once. Primary diagnostic contrasts: Full versus PriceMetadata and Delta versus
PriceMetadata. PriceMetadata versus MetadataAvailability is secondary. Report
all forecasts, mean/per-endpoint MAE and5/10-date-block paired95% intervals with
2000 draws; all exploratory and unadjusted for project-wide selection.

A separate fixed inference comparison replaces only full-text columns with the
nearest strictly earlier same-type cached document already public, keeping the
same fitted head, receiving price, metadata and preprocessing. Report donor
eligibility and compare only identical eligible rows. No donor labels or future
texts are used. Save selected hyperparameters, fitted states/designs and private
paired predictions; no raw data/weights published.

These event-trained linear references do not replace dense price pretraining or
test arbitrary nonlinear interactions. Squared fitting differs from MAE selection.
Source/model_text scope and encoder-vintage limitations remain. The old validation
has been repeatedly inspected; this is not an independent final confirmation.

[Result pack](../../results/fed-price-text-references-v1/summary.md) records every
candidate and uncertainty; no hyperparameter expansion or outcome-based subgroup selection.
