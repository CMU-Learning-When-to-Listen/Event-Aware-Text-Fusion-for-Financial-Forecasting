# Distribution-aware event-token forecasting: frozen experiment design

Owner: Nicole. Status: both dense foundations completed60 epochs and passed
CUDA save/reload checks. All four event adaptations also completed200 passes/800 updates with matched
initial states, immutable foundations and exact selected-checkpoint replay.
The final-refit/development pipeline has34 focused CPU checks. All four refits
and frozen149-document development scoring completed; neither text arm improved
the observed price or metadata forecast. [Results](../../results/event-distribution-fusion-v1/summary.md)
remain exploratory, with no confirmed text-content benefit. The December1 user instruction authorizes this integrated
model experiment while retaining the33-task research and evaluation framework.
It supersedes the earlier requirement to obtain a useful frozen reader before
trying adapted tail blocks, for this finite package only.

## Hypothesis and motivation

The existing dense price encoders optimize a signed-return point forecast,
while event readers have only114 early fitting documents and57 later original-
training development documents. Frozen readout/attention variants have fitted
earlier events but selected zero correction on later ones. Separately, the
[price-only quantile diagnostic](../../results/calendar-risk-quantiles-v1/summary.md)
finds accessible conditional-risk information. We therefore test whether
explicitly learning price uncertainty and allowing event content to interact
with price tokens inside adapted Transformer blocks is a better route to
conditional signed-return prediction. This is a hypothesis; the risk result
does not establish a median or text benefit.

Multi-horizon covariate interaction is motivated by
[TFT](https://arxiv.org/abs/1912.09363), and joint text/time-series reasoning by
[MSE-ITT](https://arxiv.org/abs/2509.19628). This is neither a replication nor a
transfer of those papers' reported performance to this small intraday cohort.
We keep the language encoder frozen and use a low-rank input projection rather
than train a large language model on a few events.

## One complete architecture

- The price foundation keeps width128, four Transformer blocks,35 completed
  OHLC bars, a linear input embedding and one learned prediction-token parameter
  replicated at six future positions. Actual past/future minute positional
  embeddings and the existing observed-to-future attention restriction remain.
- Its shared state predicts the six return medians and positive lower/upper
  widths, giving ordered .1/.5/.9 quantiles in basis points. All scales use the
  pinned dense fitting set only.
- The event model preserves an immutable copy of the full price foundation.
  After its first two blocks, metadata and current/strictly-past same-kind text
  chunk tokens enter a separate copy of the final two Transformer blocks.
  Project frozen1024-dimensional Qwen chunks through rank16 into128 dimensions;
  retain source, within-document order and log-age embeddings and all chunks.
  This is token-level early interaction inside the adapted tail, rather than
  pooling one text vector into a frozen price readout.
- A zero-initialized linear residual readout produces a bounded correction
  relative to the immutable price median, scaled by its predicted uncertainty.
  Width modulation is positive. Zero correction remains an exact available
  reference after adaptation because the original foundation is never mutated.
- Every event update also trains on a batch of permitted dense price windows
  through the adapted tail with null event inputs. This dense replay constrains
  adaptation using price supervision beyond the114 event examples. Its
  effectiveness is part of the package hypothesis, not an assumed guarantee.

## Finite2×2 comparison

Both foundations start from identical initial parameters and use identical
orders, schedules, precision and exposure. Both train width calibration heads.
The only foundation factor is whether auxiliary tail-loss gradients enter the
price representation and median head.

| Representation training | Metadata control | Text-content arm |
|---|---|---|
| `joint`: price MAE plus tail supervision to shared representation | `joint-meta` | `joint-text` |
| `detached`: same numerical loss; auxiliary gradients restricted to width head | `detached-meta` | `detached-text` |

In each pair, keep exactly the same current/past token slots, masks, order, age,
availability, token lengths, metadata and initialization. The control zeros
only the1024 semantic channels. Thus document length or prior-document
availability cannot masquerade as a content advantage. Each control is trained
separately. The immutable foundation forecast is also retained in every table.

The primary integrated design is `joint-text` versus `joint-meta`; the detached
pair and difference between the two content gains are secondary mechanism
checks. Do not choose a new primary design from the old validation scores.
This comparison does not independently isolate early fusion, replay, projection
rank or every change from historical readers; those are a declared package.

## Fixed training and evaluation

Dense inputs: native `SPX-PX6-CAL-GRID5-DEC-v1`, manifest SHA256
`5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4`.
Fit144244 windows through2015; select36032 in2016–2017 with disjoint full
support. No2018–2019 dense score or test arrays are opened by foundation fits.
Each completes60 epochs, batch2048, AdamW3e-4/weight-decay.01, cosine to1% of
initial rate and gradient clip1. The objective is six-horizon MAE plus.25 times
the mean .1/.9 pinball loss, divided by one fixed mean fitting target scale.
Select the earliest minimum of six-horizon median MAE. A fit-only three-update
CUDA save/reload smoke restores the complete initial trajectory before training.
Keep complete loss, exposure, clipping and learning-rate traces;60 epochs are
not a global convergence certificate. Incomplete budgets exit nonzero and can
resume only with the exact source, inputs, recipe, order and optimizer state.

Event inputs: all171 eligible original-training DEC documents, corrected pinned
Qwen caches, identical20/30-minute labels, the existing114/57 support-purged
chronology and fit-only metadata scaling. Earlier chronological CV folds cannot
reuse a foundation fitted on their later price outcomes; no three-fold claim is
made for this neural experiment. Historical repeated exposure remains explicit.

For each event arm, train200 full passes, batches of32 event documents and2048
dense replay windows per update. Use1e-4 for copied pretrained tail blocks and
1e-3 for new projections/readouts; AdamW weight-decay.01,20-update warmup then
cosine to1% of initial rates, gradient clip1. Point MAE plus.25 outer-pinball is
used for event20/30 horizons and dense-replay six horizons, with replay weight1
and the same fixed bp scale. Evaluate update zero and every10 full passes;
select the earliest lowest weighted event20/30 median MAE. Report all200-pass
traces, not just the winning checkpoint. Zero correction remains eligible.

Only after source/input/smoke/trajectory checks and this selection are complete
may a separately reviewed final-refit/scoring manifest execute. Transfer a
selected full-pass budget as full passes on all171 training documents; do not
silently transfer it as equal updates. Freeze all four refits, preprocessing and
predictions before the single comparison on149 previously exposed validation
documents. That remains development evidence, never independent confirmation.
No original test or unapproved confirmation outcomes are permitted.

Use inverse-document-count per release instant for event fitting and evaluation.
The primary endpoint remains equal mean20/30-minute signed-return MAE in bp.
Quantile scores are secondary and cannot replace failure on that endpoint.
Report fixed paired5/10-date exploratory intervals and all arms, including
failures. Meaningful content interventions require a nonzero selected candidate.

## Execution, evidence and limits

Use at most two concurrent one-H200 jobs. The two foundations run in parallel;
the four event arms follow as two slots with explicit scheduler dependencies.
Each foundation has a finite3500-second process budget inside a65-minute job;
each event arm has a finite3000-second budget inside a55-minute job. All source,
input, selected checkpoint and prediction fingerprints are recorded. Retain
private arrays/checkpoints, publish aggregates and update the existing research
registry. W&B starts offline on execution resources; authenticated cloud sync
and artifact readback are a subsequent verified delivery step.

The design does not manufacture independent news events, policy expectations,
historical release-time bytes or a verified supplier bar convention. These
limitations survive an architectural improvement. New market data acquisition
and independent confirmation remain governed by the existing metadata/selection
contracts. No guarantee of improved market forecasting follows from GPU capacity,
auxiliary losses, early fusion or a successful synthetic interaction test.

The [initial design review](design-review.md) retains alternatives and concerns;
this README and the frozen runnable recipe resolve its earlier250-update and
volatility-clipping suggestions, which are not the adopted training procedure.

## Locked final-refit and development-scoring contract

The completed inner selections choose20/20 passes for joint Metadata/Text and
30/40 for detached Metadata/Text. Transfer these as full passes on all171
original-training documents:120/120/180/240 updates, respectively. All refits
start from the saved exact common initial state for their foundation pair.
The learning-rate horizon remains200 full passes on the refit population
(1200 updates), with the same20-update warmup and cosine function; stop at the
selected pass without further stopping or validation selection. Unequal selected
refit exposure is explicit and is not a fixed-budget causal comparison.

Reconstruct raw metadata from the train-only pack using its recorded scaler and
refit the weighted scaler on all171 documents. The reconstruction retains the
stored float32 rounding; independently reconstructed original raw metadata must
agree within predeclared rtol/atol1e-6, and the actual frozen refit scaler is
used for development. This is a numerical limitation, not a new information input.

All four complete refits, tensor/checkpoint/source fingerprints and the common
scaler are required before building the149-event DEC development inputs. Verify
IDs, anchors and20/30 targets against the existing EMB reference and disjoint
full physical support; never substitute EMB history for DEC history. Keep
development outcomes separate from feature-only arrays. The trusted preparer
constructs and checks those labels only after all four models are frozen;
the prediction process never reads them. The later scoring marker gates the
scorer process first label access, not the preparer or historical project
exposure. This is an operational boundary, not an OS isolation guarantee. Strictly earlier
same-kind donors may come from original-training or already released development
documents; no future outcomes or documents enter a forecast.

Freeze all four refit forecasts and both corresponding immutable price baselines
before the once-only score. The primary comparison remains joint-Text versus
joint-Metadata. Report all arms and both price baselines, both content gains,
and their difference. Use the existing circular date-block percentile procedure,
2000 draws and fixed5/10-date blocks, without multiplicity adjustment. These are
exploratory intervals on repeatedly exposed development outcomes. No original
test or independent-confirmation score is authorized by this contract.
