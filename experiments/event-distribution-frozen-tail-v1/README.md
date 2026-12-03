# Frozen event-tail control

Status: both frozen-tail arms completed200 passes/800 updates with matched
initial tensors and immutable foundation/tail hashes. The [reused inner-development
comparison](../../results/event-distribution-frozen-tail-v1/summary.md) is complete;
no reliable frozen-tail or text advantage was established. This is one bounded E03
mechanism comparison against the completed joint-foundation adapted-tail arms
of [event-distribution-fusion-v1](../event-distribution-fusion-v1/README.md).
It tests whether adapting the copied final two price blocks affects this event
reader, with the original joint foundation and inputs held fixed. The frozen
tail still processes event tokens; new event projections and readouts train.

Run exactly two independent arms: Metadata (semantic vectors zeroed) and Text
(real semantic vectors). Both use the original 114 fit / 57 inner-development
events, train-fitted metadata scaler, corrected Qwen embeddings, and the pinned
144,244-window dense replay population. Reuse the completed joint foundation's
selected checkpoint; do not retrain it. Match the original training recipe:
200 passes / 800 updates, event batch 32 and replay batch 2,048, BF16, AdamW,
two original optimizer groups, learning-rate schedule, objective and batch
order. The copied tail receives no gradients or optimizer updates. Preserve
update zero as a candidate and select the earliest lowest weighted 20/30-minute
inner-development MAE, evaluated every 10 passes. Capture complete learning
curves, trainable parameter count and initial/final frozen-tail fingerprints.

Compare each frozen-tail arm with its same-input joint adapted-tail partner,
and compare Text with Metadata within each setting. Retain all four trajectories
and the immutable price reference; selection may return zero. These are repeated
inner-development diagnostics, not an independent test or confirmation of text
benefit. No 149-event development outcomes or original test data are opened.
Changing whether the tail trains also changes its optimizer updates, so the
comparison addresses that component rather than proving a universal mechanism.
Offline W&B IDs are `event-distribution-frozen-tail-joint-metadata-v1` and
`event-distribution-frozen-tail-joint-text-v1`; use separate output directories.
