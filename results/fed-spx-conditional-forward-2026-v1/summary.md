# Eight new dates: the selected local-price advantage does not transfer

This frozen, no-fit check used eight2026 Fed release dates from a free archive. The code, cohort, model states, text inputs and score rule were fixed before numeric candidate market values were opened; text predictions preceded price-history parsing, and all forecasts preceded future-price parsing. No fitting, checkpoint selection or exclusion based on realized moves was performed. All eight dates passed the fixed OHLC rules. This is a conditional forward check, **not certified independent confirmation**.

| Frozen operational forecast | Mean20/30-minute MAE (bp) |
|---|---:|
| Persistence | 9.235015 |
| GlobalPrice | 9.038276 |
| LocalPrice | 9.421733 |
| NoPriceMetadata | 9.674087 |
| TextOnly | 9.101306 |

Selected Metadata, Text, removed-text and past-only paths equal LocalPrice exactly because their previously selected correction readouts are zero. Tensors were verified and the equality is a functional reduction; new semantic fusion was not executed. It is not evidence that language has no information. The no-price text reference is a separate frozen full-text-plus-metadata Ridge, not pure text.

| Fixed contrast (reference minus candidate) | Gain (bp) | Relative gain | Exploratory5-date95% interval | Leave-one-date-out gain range (bp) |
|---|---:|---:|---|---|
| LocalPrice_vs_Persistence | -0.186718 | -2.02% | [-0.530772, +0.157335] | [-0.289024, -0.031479] |
| TextOnly_vs_NoPriceMetadata | +0.572782 | +5.92% | [-0.305006, +1.450569] | [+0.284603, +0.879458] |

LocalPrice is worse than Persistence on average and under all eight leave-one-date-out summaries. Its earlier2.20% reused-development point gain therefore does not recur in this new period. The separate no-price text-plus-metadata reference has a favorable0.572782bp (5.92%) point contrast against metadata, positive in both first/last-four groups and every leave-one-date-out average. Its exploratory interval still crosses zero. This is an interesting follow-up signal, not proof of text value; its selection metadata reference is also worse than Persistence. GlobalPrice has the lowest MAE among these listed frozen paths, but choosing it after reading these outcomes would be post-result selection.

All intervals, event-type, first/last-four and eight leave-one-date-out values are in [metrics](metrics.json). Only eight dates exist, so the predeclared10-date block is ineligible and the fixed positive-confirmation rule cannot pass. Text-versus-Metadata has zero variation by construction; its[0,0] interval is not certainty that text lacks information. Current Fed bodies are not certified historical release-time versions, and rounded cash-index bars and observed-at-close availability remain assumptions. No causal monetary-surprise, executable-price, trading-profit or broad language-uselessness claim follows.

The [pre-outcome protocol](../../experiments/fed-spx-conditional-forward-2026-v1/README.md), input/forecast receipts, outcome-access marker and [provenance](provenance.json) retain the gates and hashes. Raw source bytes, private forecasts and commands remain in private storage. Source code commit is`c0386ac931a93273c0e155c6c6566e64d9c974f9`.

An independent analysis rederived all13forecast paths and7contrasts from the eight source CSVs and frozen predictions, including all horizon/type/leave-one-date-out/early-late summaries and5000BASIC replicates. Checkpoint, status, model-tensor, raw-file and prediction-receipt hashes and stage order matched. The private review hash is retained in provenance.
