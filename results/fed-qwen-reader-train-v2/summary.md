# Corrected framing does not rescue the fixed inherited-price reader

Both train-only selections completed. All ten arms selected the zero-update
reference among the evaluated checkpoints. Corrected text features reduce
fitting error, but no tested trained checkpoint beats the frozen price forecast
on the later **original-training-period** development subset. This is not an
evaluation on the original validation or independent confirmation set.

| Reader | Raw final fit MAE | Default final fit MAE | Raw final inner-dev MAE | Default final inner-dev MAE |
|---|---:|---:|---:|---:|
| PriceOnly | 25.942207 | 25.942207 | 16.128302 | 16.128302 |
| MLP-Metadata | 23.588690 | 23.588690 | 18.414663 | 18.414663 |
| MLP-Text | 11.600941 | 11.401591 | 19.728853 | 23.076975 |
| Attn-Metadata | 23.015520 | 23.015520 | 21.379972 | 21.379972 |
| Attn-Text | 11.598103 | 10.701605 | 21.343370 | 18.112904 |

All entries are equal-release-instant mean20/30-minute return MAE in basis
points after250 updates. The shared initial fit MAE is27.105307; initial and
best evaluated inner-development MAE is13.875482. The table's final-step
errors are training diagnostics, not selected forecast performance.

![Fit and original-training-period development curves for both policies](figure.png)

## Controlled comparison and checks

The 171 original-training documents are split into114 fit documents on110 dates
and57 inner-development documents on55 dates. Full price support is disjoint
between those subsets. The same inherited128d/depth4 price Transformer, inputs,
initial reader weights, five reader structures, optimizer settings and training
exposure are used across framing policies. This is the existing inherited
checkpoint, not the fresh Colab price-comparison winner.

The price-state arrays match bitwise. All PriceOnly and metadata-control fit,
development and gradient traces agree within1e-6. Each selected update was
independently recomputed as the earliest minimum among recorded checkpoints.
Both real-input audits name train files only. Final refitting and the original
validation path were disabled; no market test was opened. The CPU scheduler
finished with exit0 after59seconds.

See [metrics](metrics.json), [provenance](provenance.json), the two full selection
files and audits in this folder, and the [frozen protocol](../../experiments/fed-qwen-model-default-v2/reader-selection.md).
`analyze.py` verifies the result from private artifacts; `plot.py` regenerates the
figure. No private vectors, weights, per-event forecasts or account details are
included in this public result pack.

## Interpretation and limits

The tested readers learn a relationship that reduces fitting loss; the observed
failure is its transfer to the later training-period subset. This does not
identify a unique cause or prove that text lacks information. All optima are
selected at the zero correction, so a language-removal intervention on these
selected readers would be uninformative.

Checkpoints were evaluated every25 updates; behavior at unmeasured earlier
steps is not established. The small event sample, previously examined
development dates, inherited price representation and fixed optimization
recipe remain limitations. Correcting tokenizer framing alone did not resolve
this configuration's failure. No backbone unfreezing, final refit or independent
confirmation is justified by these results. Training-convergence diagnostics
and source/confirmation gaps remain distinct unfinished tasks.
