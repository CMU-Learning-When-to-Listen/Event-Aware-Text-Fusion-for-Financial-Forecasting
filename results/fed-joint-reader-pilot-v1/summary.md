# Frozen-price nonlinear readers select no adaptation

**November 29 input-policy qualification:** the historical Qwen cache uses custom `raw-content-v1` framing without the pinned tokenizer default terminal marker. The numeric results below remain the observed results for that custom protocol. They do not evaluate the corrected model-default cache; see [the input-policy audit](../qwen-input-policy-probe-v1/summary.md) and [corrected cache protocol](../../docs/FED_QWEN_INPUT_POLICY.md). No corrected market result is available yet.


The fixed CPU pilot completed. Nonlinear text readers reduced fitting error,
but none improved the chronological training-period development score at the
scheduled25-update checkpoints. The predeclared rule selected update0 for all
five arms. This is a failed adaptation attempt, not a language-value result.

| Reader | Parameters | Fit MAE:0→250updates(bp) | Dev MAE at250(bp) | Selected updates |
| --- | ---: | ---: | ---: | ---: |
| PriceOnly | 4161 | 27.105307→25.942219 | 16.128304 | 0 |
| MLP-Metadata | 38465 | 27.105307→23.588696 | 18.414658 | 0 |
| MLP-Text | 38465 | 27.105307→11.600936 | 19.728867 | 0 |
| Attn-Metadata | 224449 | 27.105307→23.073534 | 21.480633 | 0 |
| Attn-Text | 224449 | 27.105307→17.750177 | 22.449022 | 0 |

The initial chronological dev MAE was13.875482bp. Every inner arm executed250
full-batch updates on114 documents(28500 document exposures), with finite gradients.
This does not establish convergence: MLP-Text fitting error was still decreasing
late, while attention fitting error rebounded after its earlier minimum. In particular,
MLP-Text fitting MAE fell57.20%, yet dev at250updates
was19.728867bp. This separates successful fitting from temporal generalization.

![Fitting error declines while chronological development error stays above the inherited forecast.](reader-curves.png)

Under the fixed selection rule, all final heads remain zero residuals. On the149
original-validation documents(139 instants/125 dates), all six forecasts—including
the inherited price reference—therefore equal18.479602bp mean MAE:16.341739 at20min
and20.617464 at30min. Removed-language and past-donor predictions are also identical.
The resulting zero gains and zero-width intervals are algebraic identities, not
evidence that language has no predictive information. No independently selected
nonzero language reader reaches this validation in this pilot.

The price checkpoint was fitted on144244 dense windows through2015 and selected
on2016–2017; it is frozen here. Head selection uses114 events before2018 and57
events from2018 throughMay2019, with no42-endpoint support intersection and no
head-dev support inside backbone selection. All architecture/settings were frozen
before this fit; all final checkpoints were saved before validation-label access.
Reloaded predictions and recomputed metrics agree exactly. Market test was not read.

This pilot uses CPU FP32 and an inherited checkpoint, with only171 original-training
documents/165 dates, up to224449 reader parameters, previously inspected dev eras
and reused original validation. Small supervision, time/category shifts, optimization
and representation suitability are not separated causally by these curves. An update
count alone is not a diagnosis. Modern encoder vintage and source-text scope remain.

Decision: stop expanding reader complexity on this sample. Complete the prepared
dense-price optimization when Nicole’s personal GPU resource is available; audit
additional release-time-certified language supervision and available expectations.
Final text efficacy requires a newly justified price reference and a suitably
powered, chronologically valid evaluation, rather than selecting a lucky validation
checkpoint. This pilot completes a bounded E01/E02 attempt and part of E04; it
does not complete those research goals or establish early-fusion results.

See [protocol](../../docs/FED_JOINT_READER_PILOT.md), [metrics](metrics.json) and
[provenance](provenance.json).
