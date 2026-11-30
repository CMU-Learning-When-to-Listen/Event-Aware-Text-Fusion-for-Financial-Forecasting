# MAE + L2 linear reference: train-only protocol

Status: synthetic solver feasibility passed; train-only CV implementation is
prepared but has not been run on market inputs. Source and protocol must be
frozen before the authorized fit. The original training JSONL has been recovered from the existing private
project archive and its SHA-256 matches the frozen input exactly. No validation or test input is opened by this
pipeline. CV is exploratory model selection, not independent confirmation.

The two-horizon objective separately minimizes `sum(q * abs(y - X beta - b)) +
lambda/2 * ||beta||²`, with normalized inverse-instant weights `q` and
`lambda = alpha / sum(original weights)`. Its dual maximizes `y @ a -
||X.T @ a||²/(2 lambda)` subject to `abs(a) <= q` and `sum(a)=0`.
Beta is `X.T @ a / lambda`; the intercept is a weighted median of `y - X beta`.
The numerical dual vector is centered then scaled inward if needed, and the
certificate is computed independently at this feasible point. Every horizon
must have solved status, primal-dual gap in [-1e-10, 1e-5] and equality/bound
violations <= 1e-8. Failed certificates suppress the corresponding MAE metric
and invalidate selection over the full alpha grid.

Install `clarabel==0.9.0` explicitly in an isolated environment; the script
does not install dependencies. The QP uses Clarabel's upper-triangular P,
zero/equality and nonnegative/bound cones, absolute/relative gap and feasibility
tolerances of 1e-10, and at most 500 iterations. See [official problem
format](https://clarabel.org/stable/python/getting_started_py/) and [solver
settings](https://clarabel.org/stable/api_settings/). Four synthetic tests
passed. On the fixed 171-row, 1,024-feature Gaussian case, gaps for alphas 1,
100, and 10000 were 1.61e-13, 4.38e-13, and 2.10e-11. The earlier SLSQP
attempt on the same synthetic case yielded 7.46e-4, 2.26e-5, and 1.10e-7,
so its solver success flag did not ensure adequate optimization. Exact numbers
may vary by numerical environment; the per-fit certificate is authoritative.

The shared training loader checks the original cache and JSONL hashes and
membership, uses the same previous-public novelty units and support-purged
fold construction, and does not call the original train-plus-validation loader.
The four existing metadata/price/full/delta feature recipes and weighted scaler,
fixed alphas (1, 100, 10000), and three expanding folds are reused. Each fold
uses one inverse-instant-weighted global RMS across both fit-only targets;
predictions are restored to basis points. Ridge is recalculated on the same
folds and alphas with its original fitting recipe. Output includes all fold
metrics, certificates, pooled scores and train-only selection. Ties use larger
alpha. The script requires a reviewed SHA-256 of its own source and refuses to
overwrite an existing output directory. Source and input hashes are recorded.

Existing Qwen features are raw-content-v1; corrected v2 has not been market
encoded. Do not claim canonical Qwen performance or independent confirmation.
The penalty and target normalization define a declared optimization recipe; the
Ridge comparison does not unconditionally isolate the loss function. No
validation-opening path is implemented. Previous-document availability reflects
the cache, not exhaustive public history or a measured monetary surprise.
