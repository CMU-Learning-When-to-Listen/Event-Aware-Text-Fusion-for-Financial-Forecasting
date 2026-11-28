# Joint future-token readers pass functionality checks; market value remains untested

Completed CPU checks, owner Nicole. The shared-query price backbone is unchanged.
The joint MLP and one-block price-query text reader accept six128d future states.
The cross-attention reader projects Qwen chunks to128d, adds chunk-order/public-age
encodings and reads them with price-conditioned queries. Both have a shared
linear residual readout initialized to zero.

Four CPU tests pass: exact initial baseline identity, unavailable-padding/NaN
invariance, safe removed-text behavior, future-text rejection and intended
query/text/attention gradients after the output layer moves. An all-removed row
has exactly zero correction; that is an inference intervention, not a trained
price-only capacity reference.

| Balanced synthetic interaction diagnostic | Updates to MSE<.001 | Final MSE |
|---|---:|---:|
| Shared joint MLP | 70 | 0.00076111 |
| Price-query cross-attention | 195 | 0.00015978 |

The four balanced price-sign×text-sign cases have analytic additive f(price)+g(text)
best MSE1. Debugging uses8d synthetic text,128d queries, no dropout, AdamW.005,
no weight decay and at most500 updates. These four cases demonstrate a functioning
interaction path; they are not market training, production convergence or a
claim that a similarly short fit generalizes.

![Synthetic interaction objectives, with the analytic additive floor.](interaction-curves.png)

A separate real-cache smoke uses four TRAIN documents selected without targets
across chunk-count ranks, including1/1/4/17chunks. The actual text dimension is
1024 and the query shape4×6×128. Frozen selected EMB price weights produce the
queries; no market targets or validation inputs are used, no optimizer runs,
and price weights are unchanged. Chunk ages are5minutes. Exact baseline identity
and padded-NaN invariance pass at the real width. A manually changed adapter
readout is used only to exercise mask invariance, not proposed as a market fit.
The actual readers have37,985(MLP) and222,529(cross-attention) trainable parameters,
which must be reported against171 training documents/165 dates. Capacity does
not establish enough supervision or generalization.

Synthetic runtime source is62b5937; expanded real-cache smoke599692d. Initial
real-cache smoke used four short documents; the expanded target-blind fixture
adds long/multiple chunks without changing the candidate or fitting outcomes.
[Metrics](metrics.json), [provenance](provenance.json) and
[protocol](../../experiments/forecast-text-adapter-check-v1/README.md) record the scope.
Private weights/cache data remain outside Git. This existing2015-era selected
backbone is acceptable for functional checks but must not leak later inner-fold
supervised labels into chronological head selection. Production price fitting,
fold-specific pretraining, matched text comparisons and confirmation remain open.
