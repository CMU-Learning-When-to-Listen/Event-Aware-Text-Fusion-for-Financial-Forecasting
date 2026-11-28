# Fixed text and metadata references on the existing Fed development cohort

Owner Nicole. Status: completed bounded diagnostic; [result](../../results/fed-text-information-v1/summary.md).
Runtime source `5288e66ce5826123e9f3abc754947a17bd4cc99d`; reviewed audit SHA256
`f5e3e8cab1b6f0ab506bd06575c7907bde99036fc3d8df0f2faf2bae57c5c003`.
Question: do low-capacity text representations improve the existing +20/+30-minute
return task beyond fixed training medians and known event schedule/category?
This is a bounded D03/D05 diagnostic. Price+metadata and fusion are later comparisons.

## Frozen candidates and population

`FED-PXTX-ALL-REL5-v2`: exact 171 train and 149 validation documents in the
completed Qwen cache. Preserve the existing five-minute text processing lag and
history embargo. Do not replace the cohort with the new dense-price calendar
cohort. Targets are the existing Close-origin cumulative log returns in bp at
+20/+30 minutes. Inferential limitations of the old bar clock remain.

Five fixed independent forecasts:

- `TrainMedian`: fit per-horizon instant-weighted empirical median.
- `EventMetadata`: Ridge on train-fitted category and weekday one-hot indicators,
  plus release-time sine/cosine (24-hour period). Excludes year, date, IDs/hashes.
- `TFIDF+none~Pool~Ridge`: train-fitted word unigrams/bigrams, min_df2, max2000
  terms, default TF-IDF L2 document normalization. No stop-word removal.
- `Qwen3-Embedding-0.6B(frozen)+none~First2048~Ridge`: cached first2048 Qwen-token
  vectors. This prefix differs from the older Llama tokenization.
- `Qwen3-Embedding-0.6B(frozen)+none~TokenWeightedPool~Ridge`: cached full-document
  chunk vectors averaged with chunk-token-count weights, then L2 normalized.
  This pooling loses document order. It is a low-capacity reference, not a claim
  of optimal aggregation or recovery of original paragraph boundaries.

Qwen features use fold-local, instant-weighted StandardScaler. Ridge fits weighted squared error,
with an unpenalized intercept, solver lsqr/tol1e-8/max_iter10000. Alpha candidates
are 1,100,10000. Squared loss differs from MAE and this limitation stays explicit.
Documents at a common release instant receive weight 1/(documents at that instant)
in fitting and scoring, so duplicate articles do not increase instant weight.

## Selection and evaluation boundaries

Sort unique training release dates, divide into four contiguous blocks with
NumPy array_split, and freeze those metadata-only boundaries before constructing
targets. Three expanding folds fit blocks1..k and evaluate blockk+1. Purge fit
events whose complete physical input/target support intersects development
support; group all documents of one date together. Fit vocabularies, categories,
scalers and Ridge within each fold. Select each representation's alpha by pooled
instant-weighted mean two-horizon MAE across the three development folds, with
ties choosing larger alpha. No validation outcomes enter selection.

`--audit-only` saves metadata-plan.json and audit.json, verifying exact event IDs,
cutoffs, full support separation and eventwise target agreement (absolute tolerance
1e-11 bp, zero relative tolerance) with the saved old validation targets. The existing endpoint loader receives an equivalent legacy
sort/dedup/09:30..16:00 price loader with an explicit validation-target upper bound;
date metadata and frozen-file bytes are scanned, but later OHLC is not converted
to numeric or used to construct labels. Preserve the original cohort rather than
silently repairing its historical support in this comparison.

After audit review, run with its SHA256. Final fitting uses all171 training
documents once per fixed candidate and scores149 validation documents once.
The runner refuses to rerun after validation-started.json or metrics.json exists.
Save private predictions/IDs/targets, all training-only selection scores and
aggregate metrics. Report date-block95% intervals (circular length5 and10 dates,
2000 resamples) for paired MAE gain over TrainMedian and metadata. Positive gain
means the candidate is better. Intervals condition on this fixed search; no
multiplicity adjustment, and the original validation is already reused exploratory
development data. Modern pretrained encoder vintage/knowledge is another limitation.

## Execution

Use `scripts/run_fed_text_information.py --help`. Required private inputs are
frozen prices, train/val JSONL, Qwen train/val NPZ and the saved exact8B validation
artifact ZIP. Run audit first; full run requires `--reviewed-audit-sha256` and
exact source provenance. If the checkout alignment differs, `--alignment` accepts
only a byte-identical copy of the original frozen alignment; the audited input hash
is retained. Raw documents, embeddings and forecasts stay private.
No test is an input or permitted output of this runner.
