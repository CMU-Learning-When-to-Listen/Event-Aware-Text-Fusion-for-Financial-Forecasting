# Future-token text readers: implementation checks

Owner Nicole; CPU checks completed for E01/E02 preparation, no market fit yet.
The existing128d price backbone and one shared prediction parameter expanded
to six future positions remain unchanged. Readers accept its six final future
representations; they add a correction through a shared final linear layer.

- `Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~Pool~MLP1-Residual`
  reuses the existing joint nonlinear head, shared across all future positions.
- `Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~CrossAttn~QueryResidual`
  projects chunks to128d and uses one four-head cross-attention block. Its
  queries come from the price-conditioned future tokens. Fixed chunk-order
  and public-document-age encodings preserve those two distinct metadata.

The available-chunk mask is mandatory. Available text with negative age fails.
Unavailable text/metadata are zeroed before projection, so padding NaNs cannot
leak through attention. A dummy key makes all-removed rows numerically safe;
their correction is exactly zero. This is an inference removed-text control,
not a separately trained price-only capacity baseline. Both readers start at
zero correction; upstream zero gradients before the readout's first update
are expected. Units/scales are the responsibility of the training runner.

Four CPU tests check baseline identity, unavailable-text invariance, no-text
behavior, rejection of future text and intended gradient paths after readout
movement. The bounded interaction diagnostic uses four balanced synthetic
price×text cases, AdamW .005/no decay/dropout0, at most500 updates, FP32 CPU.
Its target MSE threshold .001 tests expressiveness/functionality only. Any
additive f(price)+g(text) has best MSE1 on this balanced product fixture.
The8d synthetic text is distinct from the1024d real Qwen cache; real-width
masked-forward parity is checked separately. This is not market training.

Before market fitting: audit every Fed history/PE/target against the selected
dense-price definition; preserve the six positions and explicit20/30minute
text endpoints. Inner chronological selection must use price backbones trained
only before each inner fit cutoff, not a supervised full-training backbone that
already consumed inner-development labels. Report trainable parameter counts
against independent release/date counts. Include price-only, price+metadata,
text-only and matched intervention comparisons. Dense-price production fitting,
frozen runner protocol and independent confirmation remain open gates.

Completed evidence: [result pack](../../results/forecast-text-adapter-check-v1/summary.md).
The expanded real-cache smoke uses four target-blind chunk-count ranks, including
1/1/4/17chunks,1024d text and six128d future states.
