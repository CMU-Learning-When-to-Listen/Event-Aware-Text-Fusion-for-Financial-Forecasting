# Frozen-price nonlinear reader pilot

Run ID: `fed-joint-reader-pilot-v1`. This is a bounded CPU pilot for E01/E02/E04,
using `FED-PX6TX-ALL-CAL-REL5-EMB-v1` and the inherited EMB depth4 checkpoint.
The code, fixed settings and input audit are frozen before fitting. No market
test labels are opened. Original validation is exploratory and has been used by
earlier work; its intervals do not provide independent confirmation.

Question: can nonlinear price-conditioned Qwen paragraph features improve
20/30minute MAE beyond matched, separately trained metadata readers? This pilot
does not replace the pending dense-price optimization campaign.

The frozen price Transformer is128d/depth4, pretrained on144244 dense windows
through2015, with its checkpoint selected on2016-2017. Its six future hidden
states and original linear predictions are cached in CPU FP32. Reader corrections
are expressed in bp using the mean of the inherited fit-only target RMS scales.
Only20/30minute endpoints receive supervision. The other four outputs are not
claimed as learned market forecasts.

Five separately fitted arms use the same original171 training documents:

| Arm | Reader inputs and structure |
| --- | --- |
| PriceOnly | Shared128→32→1 GELU residual over the frozen price states |
| MLP-Metadata | Existing joint MLP;1024 language channels zero plus15 metadata features |
| MLP-Text | Same MLP; token-weighted normalized1024d document embedding plus metadata |
| Attn-Metadata | One128d/four-head cross-attention block; language channels zero; chunk structure, metadata, order and age retained;32d GELU residual readout |
| Attn-Text | Same attention reader with all ordered1024d paragraph embeddings plus metadata |

Metadata comprises five predeclared release types, five weekdays, release-hour
sine/cosine, log token count, previous statement/minutes availability, and log
days since that strictly past document. The last three are available at decision.
All metadata standardization uses the permitted fit events only. Language vectors
are multiplied by32 (sqrt1024), fixed before fitting. No paragraphs are truncated.
Metadata/text partners have identical initial module weights and nominal shapes;
their effective active-feature capacity differs. This is a capacity-aware paired
comparison, not a proof that all effective capacity has been equalized.

Head fit uses original-training dates before2018; head development uses dates
from2018 onward throughMay2019. Development support must start after the inherited
price checkpoint's selection period. All35 observed bars plus decision/target
bar endpoints are checked for intersection; crossing fit events are purged.
Prior project-level inspection of2018-2019 remains a limitation.

Fixed AdamW settings: lr.001, weight decay.01, gradient clip1. Full-batch updates
optimize equal-instant raw20/30minute MAE divided by one inherited constant scale.
At most1000 full passes per arm, evaluate every25, minimum250 updates, and stop
after250 updates without an earlier development minimum. Update0 is eligible.
Each inner arm has a600second safety cap; exceeding it aborts before validation.
Training/development MAE, preclip gradient norms, updates, examples and times are
saved. A step count does not establish convergence.

After all choices, fresh readers are fitted on all171 documents for their own
selected update count. Metadata scalers are fitted on those171 documents. Final
weights/hashes are saved before validation labels are accessed. No validation
checkpoint selection, architecture expansion or hyperparameter search occurs.

Primary contrasts are MLP-Text minus MLP-Metadata and Attn-Text minus
Attn-Metadata, expressed as baseline MAE minus candidate MAE. Secondary contrasts
compare price-only to the inherited forecast, metadata to price-only, and the
attention/MLP packages. Equal-instant weighting and paired circular5/10-date block
intervals use2000 draws. All contrasts are exploratory without multiplicity
correction; improvements cannot be promised.

Same-fitted-text-head inference interventions remove language only or replace
it with the nearest strictly previously public same-type cached document.
Receiving metadata stays fixed. All donor paragraphs remain, with their own
order and true age relative to the receiving decision. Thus attention donors
change content, length and age jointly. These are sensitivity interventions,
not independently retrained baselines or causal counterfactuals.

The modern text encoder's knowledge vintage, source/model_text scope, inferred
bar-label convention, small event sample and inherited price optimization remain
limits. We retain negative results and zero-update selections.
