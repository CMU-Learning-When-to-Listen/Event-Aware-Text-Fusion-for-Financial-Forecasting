# Volatility-aware semantic innovation: fixed package comparison

Status: native training, locked full-training refits and frozen paragraph encoding are complete; the later-development score is pending. Native event selection retained zero metadata and text corrections. This is one
substantial, bounded successor to the failed paragraph event package. It retains
the original signed-return question and 20/30-minute primary event endpoint.
Neither this development experiment nor a re-score of the old149 documents is
independent confirmation.

## Hypothesis and finite decisions

The previous early-fusion model can fit an artificial signal, yet its selected
forecasts do not improve with text. Its median correction is bounded by an
immutable ordinary-price interval width; about54.5% of114 fit target/horizon pairs
are outside that interval, but selected corrections on56 development documents
are far from saturation. Thus the cap is a function-class restriction, not an
established explanation for failure. Current representations also use one global
input scale across regimes. We test a package that makes causal volatility
explicit and learns a text-only innovation above a separately trained, frozen
price+metadata reference. No favorable component is selected after outcomes. For this batch the engineering
advance target is a5% relative reduction in primary MAE versus the frozen
metadata reference, with both predeclared paired intervals favoring Text. This
is a development decision target, not a claim of trading value or independent
statistical confirmation. Report all outcomes even if this target is missed.

The local normalization idea is informed by [RevIN](https://github.com/ts-kim/RevIN)
and [Non-stationary Transformers](https://github.com/thuml/Nonstationary_Transformers),
not a claim that those methods establish financial predictability.

## Price stage: two simultaneous, matched candidates

Use the existing pinned native DEC cache:144244 fit windows ending before2016,
36032 selection windows in2016-17, and no score tensors. Keep all six targets,
35 OHLC bars,128 hidden dimensions,4 blocks,4 heads,FF512,dropout.1 and one
shared prediction-token parameter repeated across six temporal positions.

Compute per-window historical step volatility from Close log-bp differences
only where adjacent observed timestamps differ by5minutes. Fit its positive10th
percentile floor and median reference only on the144244 fit histories. Define
r=max(step_vol,floor)/median_reference. Global uses r=1; Local uses actual r.
The raw history is divided by the existing global input scale times r. Add a
learned linear embedding of log(r) to observed and future tokens; Global sees
zero for this conditioning value. Both candidates share architecture and initial
parameter tensors, and start with zero median readout. Outputs are unbounded
linear medians scaled by the existing per-horizon fit target RMS times r.
Ordered widths use positive softplus outputs with fit-only calibrated starting
widths; width loss sees detached price features so it cannot alter the median
representation through its auxiliary path. All final scores remain in raw bp.

Both candidates run60 complete epochs, batch2048, AdamW3e-4/weight decay.01,
clip1, cosine schedule over60 epochs, FP32 parameters and H200 BF16 autocast.
Train mean six-horizon raw-bp MAE plus.25 outer pinball, divided by one common
fit target scale. The width path is detached as above. Evaluate every epoch;
select earliest minimum raw six-horizon selection MAE, retaining zero-return
candidate. Save full curves, exposure, calibration, initial tensors and reload
checks. Local is the prespecified foundation for the new joint package even if
Global performs better; report both, never silently choose the better package.

## Event stage: fixed baseline and exact-null semantic innovation

Use the existing170-document paragraph pack (114 fit /56 later original-training
selection),5359 full paragraph vectors; do not restore the excluded unknown
paragraph-boundary document. Price parameters remain frozen.

First train an unbounded price+metadata residual over all six horizons, with
separate median and width heads, using the15 fit-standardized metadata features
and the six price query states. Select on weighted20/30 raw MAE. Then freeze the
entire metadata reference. Text training learns only a semantic residual.

The semantic module uses full-rank1024-to128 projection, modality normalization,
current/past paragraph slots with source/order/age, and explicit pooled current,
prior and current-minus-prior tokens. Six price-conditioned queries cross-attend
to this semantic bank through two128d blocks. It predicts an unbounded location
increment scaled into bp by the causal local scale. Its contribution is
f(real semantics, same context)-f(zero semantics, same context), guaranteeing
exactly zero under null semantics. Dropout in this paired branch is disabled.
Width modulation uses detached semantic features; it is secondary. There is no
dense replay loss on text parameters, because the price and metadata models are
frozen and must remain bitwise unchanged.

Each event stage uses200 complete passes /800 updates, batch32, AdamW1e-3,
weight decay.01, clip1,20-update warmup and cosine decay. Supervise all six
raw-bp return targets with the same positive release-instant weights and common
global loss scale; selection remains earliest minimum20/30 MAE at pass0 or each
10passes. Preserve a zero-innovation candidate, all fit/selection curves and
finite gradients. Before full training verify null equality, frozen-base
isolation, checkpoint replay and a known synthetic semantic signal. A failed
functional gate is repaired before fitting, with the failed attempt retained.

## Locked follow-through and comparisons

After both price selections and both event stages freeze their selected pass
counts, refit the full pipeline on every permitted original-training price
window (205201) and all170 paragraph-eligible training events, fitting calibration
and metadata preprocessing there. Transfer selected full-pass counts unchanged;
no new selection on later outcomes. Full event learning rates use the same fractional-pass schedule: five warmup passes (30 updates for170 events) and cosine through200 passes (1200 updates), stopped at the locked selected pass count. Freeze every reference and candidate before
encoding/scoring the eligible later paragraph cohort (expected142 of149, with
membership determined solely by the existing paragraph-source rule).

Report GlobalPrice, LocalPrice, LocalPrice+Metadata and LocalPrice+Metadata+Text
on identical later events, plus persistence and train-only medians. Primary is
Text versus Metadata weighted20/30 MAE; report all six horizons and proper
q.1/.5/.9 pinball as secondary. Use the existing fixed5/10-date paired percentile
bootstrap (2000 resamples), explicitly exploratory and selection-unadjusted.
Before opening later labels, the secondary risk comparison also freezes the initial Global and Local interval forecasts: zero median and the existing fit-calibrated widths, scaled by the same causal ratio. Compare selected Local versus its initial interval and selected Global using paired six-horizon mean pinball, the same5/10-date bootstrap and empirical80% coverage/width. This separates the value of local scaling from additional learned distribution information; it does not replace the signed-return primary endpoint.

A representation package effect is not an isolated causal attribution. Existing
149-event development has already been used; it cannot confirm the hypothesis.

At most two simultaneous single-H200 jobs. All source, input, checkpoint,
normalizer and split fingerprints, precise commands, curves and failures are
retained. Source and aggregate findings go to GitHub main; only essential evidence
goes to Drive and actual training records/weights to the private W&B project.
Do not infer a guarantee of accuracy from this design.

## Implementation interface (shared contract)

`model/volatility_innovation.py` owns the model classes and calibration helpers.
`VolatilityPriceTransformer(calibration, mode)` accepts RAW [B,4,35] log-bp
history and [B,35] minute offsets. Modes are `global` and `local`. Forward returns
`median` [B,6], `quantiles` [B,6,3], `price_hidden` [B,6,128], and `scale_ratio`
[B]. Calibration JSON contains `input_scale`, six `target_scales`, `vol_floor`,
`vol_reference`, and positive[6,2] `width_scales` for each mode; helper details
must be agreed before execution. Price weights are identically initialized across
modes (excluding deterministic calibration buffers).

`EventMetadataResidual` consumes the frozen price result and [B,15] metadata.
`SemanticInnovationResidual` consumes its frozen reference, metadata and existing
current/prior semantic batches, masks and ages. It returns the same median and
quantile schema. Both heads use unbounded location; null semantic input must
produce exactly the frozen reference at initialization and after training.
The head runner must verify frozen tensors and cannot update price or metadata
while fitting text. No existing execution source/checkpoint is modified.
