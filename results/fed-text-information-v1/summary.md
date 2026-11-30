# Fixed text references show no resolved development MAE advantage

**November 29 input-policy qualification:** the historical Qwen cache uses custom `raw-content-v1` framing without the pinned tokenizer default terminal marker. The numeric results below remain the observed results for that custom protocol. They do not evaluate the corrected model-default cache; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md) and [corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md). No corrected market result is available yet.


Completed, owner Nicole, runtime source `5288e66ce5826123e9f3abc754947a17bd4cc99d`.
The fixed TF-IDF and frozen Qwen Ridge references do not establish a text-only
advantage over release metadata on the existing `FED-PXTX-ALL-REL5-v2` validation
events. Full-document pooled Qwen does not clearly improve over its first2048-token
reference. These are reused exploratory validation results, not an independent
test or evidence that text is generally uninformative.

## Same-event comparison

All forecasts use the exact149 validation documents /139 instants /125 dates.
Each release instant has total weight1; the primary summary averages MAE at
+20 and+30 minutes in bp. Positive paired gain means the candidate has lower MAE.

| Forecast | +20m MAE | +30m MAE | Mean MAE |
|---|---:|---:|---:|
| `TrainMedian` | 16.150023 | 20.454079 | 18.302051 |
| `EventMetadata` | 16.133775 | 20.453996 | 18.293886 |
| `TFIDF+none~Pool~Ridge` | 16.133167 | 20.454075 | 18.293621 |
| `Qwen3-Embedding-0.6B(frozen)+none~First2048~Ridge` | 16.093165 | 20.671644 | 18.382404 |
| `Qwen3-Embedding-0.6B(frozen)+none~TokenWeightedPool~Ridge` | 16.051459 | 20.753660 | 18.402560 |
| `Persistence` | 16.154602 | 20.484243 | 18.319422 |

| Candidate versus reference | Mean gain (bp) | 10-date block95% interval |
|---|---:|---|
| TF-IDF versus metadata | +0.000265 | [−0.003117, +0.003931] |
| Qwen first2048 versus metadata | −0.088519 | [−0.512481, +0.315097] |
| Qwen full pooled versus metadata | −0.108674 | [−0.707980, +0.475848] |
| Qwen full pooled versus first2048 | −0.020155 | [−0.279987, +0.237144] |

![Instant-weighted validation mean MAE for the six forecasts, and paired text-minus-metadata gains with ten-date block intervals. MAE axis is zoomed; all text-gain intervals cross zero.](text-reference-mae.png)

`EventMetadata` gains0.025537bp over `Persistence`, interval[−0.128908,+0.188146];
even this small point difference is unresolved. [Metrics](metrics.json) include
both five- and ten-date block intervals, all training-fold selection scores,
the exact audit, and descriptive event-type breakdowns. Type groups are not
selected experiments or independent confirmations. The intervals use2000
circular ordered-date block resamples, retaining instant weights within dates.
They condition on the fixed candidates and do not correct for all previous research.

## What was fitted and verified

Train has171 documents /167 instants /165 dates. Three expanding folds use
42→42,84→45 and129→42 fit/development documents, respectively. Four contiguous
date blocks were fixed before target construction. Complete physical history
and target support is disjoint at every fold boundary and across train/validation;
no event needed removal in this sparse cohort. The final171-document fits use
training-only chosen alpha values, then evaluate the149-document validation once.

All four Ridge references choose alpha10000, the upper boundary of the fixed
{1,100,10000} grid, on training-only pooled temporal MAE. Qwen uses fold-local
instant-weighted standardization; TF-IDF vocabulary and metadata categories
are fold-local. The all-boundary selection favors strong shrinkage within this
grid. It neither proves the optimal regularization has been found nor excludes
other representations/objectives. Ridge fits squared error while selection
uses MAE, another explicit limitation.

The full representation averages each pinned Qwen chunk vector using its token
count and L2-normalizes the document vector. This covers all tokens but discards
order. Successful coverage alone does not validate that this pooling preserves
the policy distinction relevant to returns; semantic/category/number probes
and novelty features remain separate pending D03/D04 tasks. This run is a
low-capacity forecasting reference, not completion of all text diagnostics.

Exact event membership, release times and text cutoffs agree with the old endpoint
definition. Each of298 saved legacy validation targets agrees within1e−11bp;
maximum difference7.11e−15bp is numerical precision. The checkout alignment has
changed since the old run, so execution explicitly used the byte-identical frozen
alignment SHA `0ab047bf9f918d798bd1c4f4eac8c6d59e0317c8d36fcb25c81a6801cfee0270`.
The runner preserves the old history/processing-lag policy. It parses numeric
OHLC only through the latest validation target, scanning later date metadata
and frozen-file bytes only. No test targets are constructed or scored.

Six CPU checks cover instant weighting (including a real duplicated-document
fit), date grouping/support purge, fit-local TF-IDF, token-mass pooling and an
unparseable post-bound price. Saved validation metrics recompute exactly from
the private forecast file. [Provenance](provenance.json) retains code/input/output
hashes; raw documents, embeddings and predictions remain private.

## Decision and limits

Do not expand the Ridge grid in response to these validation outcomes. Complete
the planned representation/novelty checks and matched price+metadata comparison,
then choose one bounded joint-model comparison from training-era evidence.
The large change from statement-heavy training to speech/board-release-heavy
validation, only139 validation instants and modern encoder pretraining vintage
limit inference. These results do not determine whether text has incremental
value conditional on prices, since joint and price+metadata fits are still pending.
