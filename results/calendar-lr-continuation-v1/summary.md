# Late learning-rate reduction does not improve this fixed continuation

The shared prefix and both matched continuations completed. At the fixed
epoch25 endpoint, retaining the original cosine schedule gives lower training
and selection MAE than switching immediately to3e-5. Training still improves
at the boundary, so this experiment does **not** certify convergence.

| State | Fit MAE (bp) | Selection MAE (bp) |
|---|---:|---:|
| Shared prefix, epoch15 | 12.563316 | 6.619986 |
| Original cosine, epoch25 | 12.445185 | 6.609677 |
| Fixed3e-5, epoch25 | 12.542941 | 6.622122 |
| Fit-only TrainMedian reference | 12.591160 | 6.626303 |

![Shared-prefix training, selection and learning-rate curves](figure.png)

The cosine branch improves selection MAE by0.010309bp from epoch15 to25 and
ends0.012445bp below the reduced-rate branch. Its last five epochs still lower
fit MAE by0.079499bp and selection MAE by0.005697bp. The lower-rate branch lowers
fit MAE by only0.020375bp over its ten epochs, while its final selection MAE
worsens0.002136bp from epoch15. These are within-run fit/selection comparisons,
not independently confirmed forecasting gains.

## Controls and provenance

The same15-epoch weights, AdamW moments, next sample order and random-number
states initialize both branches. Each performs710 additional optimizer updates
on the same144244 fit windows, reaching1775 cumulative updates. Both use the same
36032-window2016–2017 selection set. No2018–2019 score, original validation or
market test was evaluated. The newly verified native cache is not presented as
a bitwise replay of the earlier L4 run.

All checkpoint hashes, identities, shared15-epoch curve prefixes, complete
exposure counts and finite logs passed verification. The branches' first
pre-update objective and gradient norm match exactly; only the learning rate
differs. Gradient clipping affects6.38% of prefix updates,1.69% of cosine
continuation updates and0% of reduced-rate updates. This does not diagnose
individual-example outliers.

The three one-GPU jobs finished with exit0 in55,50 and38seconds. The prefix ran
first; only the two continuations ran concurrently. See [metrics](metrics.json),
[provenance](provenance.json), the full epoch curves and optimizer-step CSVs in
this folder. `analyze.py` independently verifies the saved comparison, and
`plot.py` regenerates the figure. Checkpoints remain in private storage.

## What follows

This result does not support an early fixed learning-rate drop for this prefix.
The original schedule is still learning at epoch25, whose endpoint is also its
best selection checkpoint. Complete that same trajectory through the already
specified60-epoch schedule before judging its late training behavior. That
extension is a separate continuation, not an equal-exposure comparison against
the25-epoch reduced-rate branch. No new architecture search, final refit or
independent confirmation is implied by this result.
