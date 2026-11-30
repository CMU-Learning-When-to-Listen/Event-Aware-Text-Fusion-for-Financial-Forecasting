# Direct price and text-change references have no resolved incremental MAE gain

**November 29 input-policy qualification:** the historical Qwen cache uses custom `raw-content-v1` framing without the pinned tokenizer default terminal marker. The numeric results below remain the observed results for that custom protocol. They do not evaluate the corrected model-default cache; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md) and [corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md). No corrected market result is available yet.


Completed, owner Nicole, source `deb41c897b8fac321d4df037b79d2a5063e9ccce`.
This CPU D05/D04 comparison uses identical171 train/149 validation documents of
`FED-PX6TX-ALL-CAL-REL5-EMB-v1`, with167/139 instants and165/125 dates.
The validation period is already reused development. Text-change Ridge has the
best point MAE in this fixed table, but its paired gain over price+metadata is
unresolved. No new independent test was scored. The price reference is
`none+PriceFeatures~none~Ridge`; full/change arms are the named Qwen+PriceFeatures
Ridge designs in the [architecture IDs](../../docs/NAMING.md).

| Fixed reference | Mean20/30minute MAE (bp) |
|---|---:|
| TrainMedian | 18.302051 |
| Metadata + availability | 18.313757 |
| Price + metadata | 18.338819 |
| Price + metadata + full Qwen | 18.457273 |
| Price + metadata + Qwen change | 18.266538 |

| Predeclared contrast | Mean gain (bp) |10-date-block95% interval |
|---|---:|---|
| Full text vs price+metadata | −0.118454 |[−0.697652,+0.441951] |
| Text change vs price+metadata | +0.072281 |[−0.061149,+0.210708] |
| Price+metadata vs metadata+availability | −0.025062 |[−0.122257,+0.044347] |
| True full text vs past same-kind donor, same fitted head | +0.060630 |[−0.324670,+0.429753] |

Positive favors the first forecast. Full/change comparisons are the primary
fixed diagnostics; price and donor comparisons are secondary. All intervals
condition on the fixed train-only selection and are unadjusted exploratory
circular date-block intervals,2000 resamples. The point improvement is not an
established text benefit or reason to select a favorable subgroup.

![Direct reference MAEs and paired text gains; all paired intervals cross zero.](reference-comparison.png)

All nonconstant arms contain type/weekday one-hot, release-hour sine/cosine,
log token count, prior-document availability and log gap-days. Twelve past-only
price summaries add close changes, range, intraday RMS and real timing gaps.
Full text adds1024d token-weighted normalized Qwen embeddings; change adds
current-minus-strictly-past same-kind statement/minute embedding.112 train and
29 validation documents have supported predecessors; unsupported/missing change
is zero with a metadata mask, not assumed unchanged language. Prior text is
nearest in the available archive, not exhaustive public history or measured
monetary surprise. This metadata baseline differs from the earlier smaller
EventMetadata baseline; scores do not isolate the effect of changing controls.

Three expanding date-grouped training folds use exact UTC full-support sets,
with zero shared fit/development bars. Categories/scalers fit within each fold.
Alpha1/100/10000 is selected by pooled instant-weighted mean endpoint MAE, ties
larger alpha. Every Ridge arm selects10000, the grid's upper boundary: the
reference is strongly shrunk, not an exhaustive representation test. Fitting
uses weighted squared error, not MAE. Final feature counts are15/27/1051/1051;
selected LSQR fits complete in4/4/10/10 iterations per endpoint, tolerance1e-8.
This is algebraic regression, not neural training convergence evidence.

The same full-text fitted estimator/scaler is used for the donor intervention;
only the last1024 transformed text columns change. All149 documents have a
strictly past same-type donor, gaps0.03125–371days. Receiving prices, metadata,
length and availability remain fixed. No donor return labels are used. This
inference intervention does not establish causality.

Saved MAEs, selection rules and reloaded predictions were independently
reproduced exactly; all149 donor times/types passed the strict availability
check. Three hand-calculated price, exact-time support and fit-only transform
tests passed. Private fitted states, designs, donors and paired forecasts stay
outside Git. [Metrics](metrics.json), [provenance](provenance.json) and
[protocol](../../experiments/fed-price-text-references-v1/README.md) record scope.
Linear concatenation cannot rule out price-conditioned nonlinear language
interactions, and event-trained references do not replace dense price pretraining.
Nonlinear joint-market training and independent confirmation remain pending.
