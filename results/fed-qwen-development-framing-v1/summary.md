# Matched Qwen framing on reused development

The default input framing did not provide a clear improvement over the fixed price/metadata reference in this exploratory follow-through. On 149 previously exposed development documents (125 release dates), default Delta achieved 18.335 bp weighted MAE versus 18.339 bp for PriceMetadata; the paired gain was 0.0037 bp with a 10-date block interval of −0.314 to 0.279 bp. These results are not independent confirmation.

| Fixed reference | 20-minute MAE (bp) | 30-minute MAE (bp) | Equal-horizon mean (bp) |
|---|---:|---:|---:|
| Training median | 16.150 | 20.454 | 18.302 |
| PriceMetadata | 16.174 | 20.503 | 18.339 |
| Raw Full | 16.100 | 20.814 | 18.457 |
| Raw Delta | 16.093 | 20.440 | 18.267 |
| Default Full | 16.511 | 21.460 | 18.986 |
| Default Delta | 16.209 | 20.461 | 18.335 |

Default Full was worse than PriceMetadata by 0.647 bp; its exploratory 10-date interval for gain was −1.226 to −0.043 bp. The paired default-versus-raw Full framing gain was −0.528 bp, with interval −1.259 to 0.268 bp; this comparison does not establish a framing effect. All intervals are conditional, exploratory, and unadjusted for multiple comparisons.

The same frozen Qwen3-Embedding-0.6B snapshot encoded each text under raw and model-default framing. The 149 documents, 510 chunks and 433,255 content tokens were identically ordered; default framing added one input token per chunk. Five Ridge heads chose alpha 10,000 using three expanding, support-purged original-training folds, before predictions were frozen. The median uses training targets alone. MAE weights each release instant equally and averages the 20- and 30-minute horizons.

The copied prediction arrays independently reproduce all six scores and 5- and 10-date intervals; the five saved heads also reproduce their predictions exactly from independently reconstructed feature designs. No model was refit for this verification. Text timing and historical availability, modern encoder vintage, price-clock convention, fixed linear heads, reused outcomes, and multiple comparisons limit interpretation.
