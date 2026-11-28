# Fit-only representation and input-path diagnostics (B02)

Status: implemented; four focused tests and a four-date original-environment CPU
smoke passed on November28; full256-date GPU execution pending. Owner Nicole.
Existing architecture `none+Transformer128x4~none~none`, existing
`SPX-PX6-CAL-GRID5-DEC-v1` cohort and DEC selected epoch14 checkpoint from
`calendar-clock-pair-v1`. No architecture, checkpoint or training change.

Question: do the selected forecast and intermediate representations depend on
price inputs, do gradients reach the intended modules, and can low output
amplitude be distinguished from a dead input path? These are diagnostics of an
existing function. Input dependence, hidden rank or a nonzero gradient cannot
establish out-of-time predictive value. A near-zero gradient of an aggregate
loss also does not alone establish a broken path.

## Fixed sample and data boundaries

Construct only the original fit support through 2015. Load calendar prices with
the checkpoint's fit upper boundary and reject mismatches in fit anchor/target
hashes and source hashes of the strict loader/Transformer. Numeric conversion
never touches select, score, original validation or test OHLC. The full unsorted
frozen file is hashed/scanned as in the loader, without numerical access to
excluded prices. Take one middle anchor on each of256 evenly spaced unique
fit dates, without looking at targets; no adaptive sample selection. One anchor
per date does not cover all intraday states. The selected weights themselves
were chosen using the previously declared select fold.

## Frozen computations

All inference/gradients use eval mode with dropout disabled, FP32 model and
inputs, no autocast and no optimizer updates. FP64 aggregates use CPU. Check
that the entire state dict is unchanged after diagnostics. Original production
BF16 outputs need not match FP32 diagnostics bitwise.

1. Record linear input embedding, output of each of four Transformer layers,
   and final norm. Report separate past/future sample-centered RMS, feature
   variance and effective rank (entropy and participation ratio of squared
   singular values). Center each token position across examples before
   flattening example×position; fixed PE across examples cannot by itself
   inflate this rank. Report uncentered RMS too. This statistic is conditional
   on the sample and centering choice, not a theorem about latent collapse.
2. For six future tokens report all15 pairs' mean cosine and hidden difference
   RMS, plus six bp-output means and population standard deviations.
3. Compare ordinary inference with: zero normalized history/fixed PE; reverse
   historical values/fixed receiving PE; cyclic next-selected-date history
   assignment/fixed receiving PE; and reverse historical value/PE pairs
   together. The last condition should preserve outputs up to FP32 summation
   error because past-token order enters through PE. It is a structural
   invariance check, not a real-market ablation. Other conditions can be out of
   distribution and do not measure a separately retrained baseline.
4. Apply a small local +1bp shift to all four OHLC channels of the penultimate
   observed bar, holding the origin normalization, other bars and PE fixed.
   Report output deltas in bp. This is one finite perturbation direction,
   not a full causal/sensitivity description.
5. Backpropagate mean per-horizon RMS-normalized SmoothL1 on the fixed sample,
   using checkpoint target scales. Weight minibatch losses by sample count.
   Report input and module gradient L2 norms, finite checks and parameter
   norms for input embedding/shared query/each block/final norm/readout. No
   optimizer step occurs. These are eval-mode gradients at selected weights,
   not the historical stochastic training gradients.

## Execution

```sh
PYTHONPATH=. python scripts/diagnose_calendar_representation.py \
  --prices "$FROZEN_PRICES" --checkpoint "$DEC_SELECTED_CHECKPOINT" \
  --out "$PRIVATE_OUTPUT" --code-commit "$SOURCE_COMMIT"
```

Exactly one visible GPU required by default; samples256, batch64, CPU threads4.
`--device cpu --samples 4` is permitted only for a <=16-date pipeline smoke.
No score/test evaluation or fitting occurs. Runner refuses an existing output
directory, records actual checkpoint/source/data/sample hashes and selected
epoch. Public `metrics.json` contains aggregates; `private-diagnostics.npz`
contains per-example predictions/targets/times and stays private. Use a new
output for smoke; never label smoke as full B02 execution.

Acceptance: successful provenance checks, finite hidden/gradient outputs,
unchanged weights and near-invariant jointly permuted input/time pairs. Then
interpret input perturbations and block-wise statistics together with the
existing fixed-baseline comparison. A failure of these checks requires
diagnosis before attributing poor forecasts to absence of predictive signal.

## Implementation verification

Four focused tests check date-balanced target-blind sampling, removal of fixed
PE from sample-variation rank, declared counterfactual semantics and joint
price/time permutation invariance, plus finite gradients through every block
without changing weights. They passed locally with PyTorch2.5.1.

The original-environment CPU smoke used PyTorch2.8.0+cu128/NumPy2.5.5, the
original selected DEC checkpoint (SHA256
`0e8e31aa894b55826ca6461857b2ceba7573b2a8e73b4d9c3330e75a3dfaf063`),
four dates and no training. Strict original fit anchor and target hashes passed;
all intended modules and inputs had finite gradients, state was unchanged,
and reversing historical value/PE pairs together changed outputs by at most
1.143e-6bp. Metrics were downloaded and SHA256 verified. This is a pipeline
smoke, not full B02 evidence or a generalization result. Execution used a
private immutable bundle of the original fixed source plus the new diagnostic
script; the script's actual SHA256 is retained in the private receipt.

An earlier local smoke was correctly blocked before diagnosis by a target-hash
mismatch across NumPy1.x versus the original NumPy2.5.5 logarithm arithmetic.
The default exact provenance gate was retained; no tolerance was added and no
held-out values were accessed to resolve this environment difference.

## Scheduler-outage execution amendment

The full256-date diagnostic may run on CPU with four threads and a600-second wall
cap in the original environment. It performs no optimizer steps; GPU allocation
is not scientifically required for these functional checks. Source/input/weight
hashes and sample definition stay fixed. CPU mode remains FP32, and the existing
production-BF16 versus diagnostic-FP32 limitation remains. This amendment is fixed
before the full diagnostic is executed; it does not relax data-parity checks.
