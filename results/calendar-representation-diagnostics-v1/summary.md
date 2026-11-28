# Selected forecast depends on observed prices; generalization remains unresolved

Completed, owner Nicole, source `38c828ffb10610efd98dc866a580c1c9e1979e58`.
`none+Transformer128x4~none~none` selected DEC epoch14 was diagnosed on256
training dates of `SPX-PX6-CAL-GRID5-DEC-v1`. These functional checks show
sample-variable representations, finite nonzero input/module gradients and
forecast changes when observed history changes. They do not establish predictive
value, generalization or an optimal representation.

One middle anchor per evenly spaced training date was selected without inspecting
targets; all144244 fit rows were reconstructed and their anchor/target digests
matched the original checkpoint. No select, score, original validation or final
test target was constructed. Model weights were unchanged and optimizer updates0.

| Inference intervention | Mean absolute output change (bp) |
|---|---:|
| Zero price history, hold receiving PE fixed | 0.405929 |
| Reverse price values, hold PE fixed | 0.568950 |
| Next selected date's history, hold PE fixed | 0.582047 |
| Reverse price and corresponding PE together | 0.000000405 |
| Penultimate OHLC shifted by1bp | 0.000660 |

The joint price/PE permutation is a structural invariance check: attention
processes the same set of past price/time pairs. Maximum output difference is
2.286e-6bp, consistent with numerical ordering differences. Value-only reversal
changes the price/time association. Zero/reassigned histories can be outside
the training distribution; response is evidence of functional dependence only.

The final normalized future-token representation has sample-centered RMS0.05109,
entropy effective rank3.011 and leading singular-energy fraction0.7165. Its
variance is computed after centering across examples at each position, removing
fixed positional effects. Low effective rank is descriptive, depends on this
sample/centering, and is not proof of latent collapse or lost financial signal.
Selected fit-sample forecast SD ranges0.442–0.758bp across horizons, compared
with realized SD9.167–19.027bp. Forecast shrinkage is not resolved by these checks.

Every expected parameter group, including input projection, all four Transformer
blocks, shared prediction token and readout, has a finite nonzero aggregate
objective gradient; normalized input gradient L2 is0.0007083. Gradients use
mean normalized SmoothL1 in eval mode without dropout, not a training convergence
or per-example usefulness diagnostic.

![Centered hidden representation variability and output changes under fixed interventions.](diagnostics.png)

[Metrics](metrics.json) retain layer statistics, prediction-token differences,
gradients and exact perturbation values. [Protocol](../../experiments/calendar-representation-diagnostics-v1/README.md)
and [provenance](provenance.json) record controls. Four focused tests and a prior
four-date strict-hash smoke passed. Full execution used the original Torch/NumPy
environment on CPU with four threads and a600-second cap, after a pre-execution
protocol amendment during scheduler unavailability. FP32 diagnosis need not match
production BF16 forecasts bitwise. Both downloaded artifacts passed SHA256;
per-window predictions remain private. B02 is complete for this selected checkpoint;
optimization/loss and temporal generalization remain separate open questions.
