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
