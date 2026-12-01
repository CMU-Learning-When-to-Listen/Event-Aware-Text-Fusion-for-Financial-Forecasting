# Text-branch diagnostics for the compact GS-Fuse joint decoder on volatility-premium targets (exploratory)

**Scope.** This is not a trained GS-Fuse checkpoint (none is available to us). `scripts/diagnose_text_joint_head.py` trains
the repository's `model.compact_return.JointResidualHead` (text projector 32 + joint MLP, zero-initialised output layer) on the
residual `premium - b[type]` of two targets, with frozen Qwen2.5-7B document embeddings as text and the four pre-release price
context columns of `targets.csv` as the price input. The price baseline `b[type]` is frozen as in `run_fed_text_residual.py`.
Train fit, validation scored once, test never read; epochs (5/10/20/40/80) by date-blocked 5-fold CV on train per arm; 5 seeds
averaged per arm. Arms: `joint` (real text), `ctx_only` (text zeroed), `joint_shuffled` (training text permuted within type;
validation text is real). Metrics: `diag_*.json`.

Cohorts: Fed `FED-PXTX-ALL-REL5-v2` (171 train / 149 validation; embedding = last-layer mean `mean_L28`, 3,584-d) and
`CAMEF-C1DS-NEXTRV-v1` (4,913 / 1,865; embedding = last-layer mean `qwen`).

## Result (validation; gain = MSE reduction over `b[type]`, average of the two heads)

| cohort | arm | chosen epochs | gain | 10-date interval |
|---|---|---:|---:|---|
| Fed (baseline MSE 0.373) | `joint` | 5 | -0.0104 | [-0.050, +0.026] |
| | `ctx_only` | 5 | -0.0006 | [-0.0024, +0.0012] |
| | `joint_shuffled` | 5 | -0.0090 | [-0.040, +0.021] |
| | paired `joint` - `ctx_only` | | -0.0097 | [-0.049, +0.026] |
| | paired `joint` - `joint_shuffled` | | -0.0014 | [-0.023, +0.023] |
| CAMEF (baseline MSE 0.111) | `joint` | 5 | +0.0004 | [-0.0007, +0.0015] |
| | `ctx_only` | 80 | +0.0017 | [-0.0002, +0.0038] |
| | `joint_shuffled` | 5 | -0.0003 | [-0.0009, +0.0003] |
| | paired `joint` - `ctx_only` | | -0.0013 | [-0.0037, +0.0009] |
| | paired `joint` - `joint_shuffled` | | +0.0007 | [-0.0006, +0.0019] |

Diagnostics of `joint` (mean over seeds):

| quantity | Fed | CAMEF |
|---|---:|---:|
| effective rank of the 32-d projected text (validation) | 5.4 | 11.3 |
| prediction divergence delta, head 1 / head 2 (mean abs change when text is permuted within type, in sd of the residual) | 0.30 / 0.37 | 0.21 / 0.09 |
| std of text part / std of price part of the first joint-MLP pre-activation | 8.4 | 11.0 |
| RMS per-parameter gradient, text projector / price columns of the first layer | 0.50 | 0.20 |

## Reading

- No collapse of the text branch: the text part dominates the first joint layer (8-11 times the price part, as the projector
  sees 3,584 inputs), the predictions move when the text is permuted (delta 0.1-0.4 sd), the effective rank is 5-11 of 32. The
  branch is used; it is not informative: `joint` is not better than `ctx_only` or than the permuted-text control (all paired
  intervals include zero), and on Fed it is nominally worse than the baseline.
- Cross-validation chose the smallest epoch count in the grid (5) for `joint` and `joint_shuffled` on both cohorts, i.e. the
  fewer updates the text branch gets, the better; the best epoch may lie below the grid.
- The per-parameter gradient ratio is below 1 but compares a 3,584 x 32 projector with 4 price columns; the total gradient norm
  was not measured, so this ratio alone is not evidence for or against collapse.
- Consistent with `results/fed-text-residual-reader-v1`: the lack of a text effect here comes with a used, not collapsed,
  text branch, so it points to missing usable signal plus over-fitting capacity rather than the branch being ignored. This
  is one decoder on two targets; it does not show that a trained GS-Fuse behaves the same.
- Limits: not the team's GS-Fuse; price context is four scalar columns, not a price encoder trained on bars; targets are the
  volatility premium / surprise, not returns; one embedding per cohort; a small epoch grid; 5 seeds; Fed validation has 149
  events.
