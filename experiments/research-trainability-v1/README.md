# Training-path diagnostics, not a financial benchmark

Owner Nicole. Run `research-trainability-v1`, planned November27,2026.
Question: can the implemented price and joint-head paths learn known targets and interpolate
a small subset of original training data when regularization is removed?

Three sequential cases on one H200:

1. `none+Transformer128x4~none~none` on64 evenly spaced training indices from the frozen
   `SPX-PX6-GRID5-v1` training tensors. No validation/test fitting or scoring.
2. The same architecture on256 synthetic histories with an explicitly known mean-history
   linear signal and six horizon-scaled targets;256 fresh synthetic inputs report transfer.
3. The existing `JointResidualHead` on four balanced price×text sign combinations. A purely
   additive function has population/finite-grid minimum MSE1 on this balanced grid.

Diagnostic settings: dropout0, FP32, AdamW initialLR.001, no weight decay, gradient clipping5,
training-loss plateau LR reduction; at most4000updates/900seconds per case. Check every50updates.
Declared fit tolerance relative to zero-predictor MSE: .001 for real64/interaction and .01
for synthetic price. A budget-limited outcome is not proof of impossibility. Production
optimization differs intentionally; these are path/capacity checks, not a new market result.

Save all curves, first-backward parameter gradient norms, input-zeroing prediction response,
weights and source fingerprints. Large/private artifacts stay on execution storage.
Original training tensors may include the separately audited historical-calendar issue;
the purpose here is to diagnose the existing path, not certify its information clock.

The user authorizes two concurrent single-GPU jobs for the broader research plan.
This job uses exactly one. No automatic architecture search or final-test evaluation follows it.
