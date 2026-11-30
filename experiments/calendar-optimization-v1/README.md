# Calendar price optimization screen

Owner Nicole; status prepared, not submitted. Implements B04/B05/B06 from the
research reset. Architecture `none+Transformer128x4~none~none`, cohort
`SPX-PX6-CAL-GRID5-DEC-v1`. Frozen OHLC hash and inferred bar-start convention
are unchanged. This is development work within previously used training dates.

Question: do the earlier batch/LR and objective choices restrict fitting or
out-of-time validation? Six SmoothL1 recipes cross logical batch2048,8192,144244
with LR3e-4,1e-3. One additional arm holds batch2048/LR3e-4 fixed and minimizes
raw six-horizon bp MAE divided by the mean fit-only target RMS. Output scales
remain per-horizon RMS; the aligned loss explicitly reverses that scaling.

The existing completed DEC batch2048/LR3e-4 SmoothL1 reference is reused after
fit/select hashes and settings match; do not rerun it. Thus six new fits at most.
Fit ends2015, select2016–17, with complete union-support purge. This runner
loads OHLC only through2017 and constructs no score fold. Scalers are fit-only.
Each recipe uses select-only checkpoint choice, with the same60-epoch ceiling,
minimum10 epochs and patience10;1800 optimizer-step seconds is a separate cap.
Compare curves at common examples and GPU seconds; report total updates,
clipping and training progress. Full-batch has at most60 updates under this
sample-matched screen: no claim of full-batch convergence is permitted.

FP32 parameters/AdamW, BF16 autocast,128d/four layers/four heads,dropout0.1,
weight decay0.01,clip1 are fixed. A2048 microbatch accumulates sample-weighted
gradients with one optimizer step per logical batch. Dropout/kernel paths may
differ from an unchunked large batch, so this is a recipe comparison. LR warms
over two passes then follows cosine to one-tenth initial LR at pass60.

Freeze the screen summary and winner selected only by minimum select MAE
(tie: recipe ID). Compare the frozen winner and existing reference on the
old-train2018–May2019 development score once in a separate evaluation step.
That reused development period is not an independent final test. Report all
candidates and conditional selection limits. No original validation or final
test labels enter this screen. At most two concurrent single-H200 jobs;
one finite sequential recipe list per GPU, not DDP or an adaptive search loop.

## Scoring preflight and final-refit boundary

The scorer requires all seven complete candidate records and checkpoints, including
the original DEC reference metrics and checkpoint bytes pinned by SHA-256. It
checks recipe identity, settings, common fit/select folds, scales, price and
source hashes, and checkpoint metadata before selecting. A mismatch, missing
field, failed or unfinished arm stops the screen; do not omit or replace an arm
after seeing results. Supply the original per-run reference directory, not the
public combined aggregate. The scorer freezes the full candidate fingerprint
manifest in the new output and exclusively creates `score-started.json` at the
screen root before any new score access. Reuse the same fixed screen root for
the campaign. This receipt prevents accidental repeats, not deliberate copying,
deletion or tampering; preserve it even if scoring fails, and investigate rather
than silently retry. Reference scoring was already performed in the prior study.

The through-2015 fit and 2016–17 selection are deliberate for this diagnostic.
A later all-permitted-training price refit is a separate final-candidate phase:
freeze the price recipe and fusion-head architecture and stopping rule first.
Do not fit the backbone through 2019 and then use 2018 labels to select a head,
because that leaks selection-period labels into price training. Do not reuse
the refitted backbone to claim the current development score.

## Fresh-input successor (CPU checked; GPU execution pending)

The historical reference cannot satisfy the exact fit-target fingerprint on the
currently inspected runtime. Preserve this campaign and its scorer unchanged;
do not claim the historical checkpoint used newly constructed bytes. The chosen
successor uses a separately frozen fit/select input cache and trains **all seven**
listed recipes, including a new `b2048-lr3e4` reference, under the same existing
architecture and per-arm optimization budget. This replaces historical reference
reuse for the successor only; it does not change the research question or make
the previously inspected development-score period independent.

Independent source review, fifteen focused tests, actual fit/select cache
validation and the fresh reference's CPU audit-only entry point passed. The
single-GPU training and scoring paths have not run on the execution platform.
This preparation does not establish training adequacy or a predictive result.

`scripts/prepare_calendar_optimization_inputs.py prepare --prices PRICE_CSV --out PRIVATE_NEW_DIR`
constructs only the fit/select folds through 2017, writes arrays and a manifest,
validates them, and prints the manifest SHA-256. The output directory must not
already exist, including after a failed preparation. Keep raw arrays private.
Pin the printed digest outside the cache; use `validate --out PRIVATE_NEW_DIR
--manifest-sha256 DIGEST` before consumption. Validation checks the pinned
manifest, configuration/source identities, array hashes and schema, sample
alignment, disjoint union support, fold boundaries and fit-only scales. This is
an integrity check against accidental changes, not tamper-proof storage. Pin the
actual runtime and parsing versions recorded in the manifest and preserve the
manifest and its digest with the campaign. A cache built on another platform is
a distinct identity unless its complete bytes and metadata verify exactly.

`scripts/run_calendar_optimization_fresh.py` consumes the verified cache for
one recipe and reuses the existing single-GPU training loop. Invoke once per
recipe with `--cache PRIVATE_DIR --manifest-sha256 DIGEST --recipe RECIPE
--out PRIVATE_ARM_DIR --code-commit COMMIT`; use the seven fixed recipe names
and one campaign root, with each output at `ROOT/RECIPE`. All seven must use
the same cache and code commit. The cache is constructed once, not recomputed
per arm. The audit-only option checks preparation without training. The older
runner and scorer retain their historical protocol.

After all seven arms finish, `scripts/score_calendar_optimization_fresh.py`
requires the complete set, validates cache, configurations, weights and sources,
freezes the select-only choice and claims an exclusive root receipt before
reading the previously exposed 2018–May 2019 development period. It evaluates
both the new reference and the winner on the same anchors and writes private
paired predictions and an aggregate paired MAE difference. If the reference
wins, it is evaluated once. A receipt is an operational guard against accidental
repeats, not tamper-proof storage; preserve it even on failure. Missing or
mismatched inputs or arms fail closed; do not substitute the historical reference.
These entrypoints have only CPU preflight and synthetic tests, no real training
or scoring. Independently review and verify the execution environment and
pinned cache before launch; this is not independent confirmation.
