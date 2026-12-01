# B06: fixed-prefix learning-rate continuation

Status: **completed; see [the verified comparison](../../results/calendar-lr-continuation-v1/summary.md).** This is a bounded diagnostic of `none+Transformer128x4~none~none @ train:SPX-PX6-CAL-GRID5-DEC-v1`, not a claim of convergence or forecast improvement. The completed seven-recipe screen is not repeated.

## Predeclared comparison

With `b2048-lr3e4-mae`, fit 15 complete epochs with the original two-epoch warmup and 60-epoch cosine schedule. Fork two separate jobs from the same verified prefix checkpoint, including AdamW moments, next shuffled order, random-number states, and best-selection history. Continue both for exactly ten complete epochs: `cosine` retains the original schedule, while `reduced` holds the learning rate at `3e-5` from the first continuation update. The ten epochs match the original selection-patience window; they do not certify convergence. There are 71 updates per epoch (the final batch is shorter), so each completed branch has 710 new updates. Selection patience is intentionally disabled for this diagnostic. All other training settings and inputs are matched. Selection uses minimum complete-epoch selection MAE, breaking ties toward earlier epochs.

Fit is 2008–2015 (144,244 windows); selection is 2016–2017 (36,032). **Do not read or score 2018–2019 development, historical validation, or test outcomes.** The selection fold is exploratory and has already been used for selection. No independent predictive claim follows. The H200 cache is a new native cache; it is not asserted numerically identical to the prior L4 cache or training trajectory.

Use the unmodified `scripts/prepare_calendar_optimization_inputs.py` to create and validate the native cache. `run_calendar_optimization_fresh.load_cached_inputs()` independently validates its exact original contract, manifest SHA, array hashes, shapes, scales, time boundaries and non-overlapping support. The continuation runner separately records its own source hash, the original contract source hashes, the new cache manifest hash, code commit and runtime. It requires exactly one GPU with native BF16 support. Prefix and both branches must use the same source files, checkout HEAD, cache manifest and reported GPU/software runtime. The checkpoint must be a **trusted local artifact** because PyTorch checkpoint loading uses pickle. Never edit the checkpoint or its completed status record.

## Execution contract

Use three new output directories on durable private storage. Run prefix first, followed by at most two concurrent separate one-GPU branch jobs. Set each scheduler job's wall time to **45 minutes** and give the runner `--wall-seconds 2640` (44 minutes) to leave scheduler teardown time. The runner watchdog begins before scientific imports and covers setup, cache validation, evaluation and output I/O; it sends TERM and, if necessary, KILL before its own limit. A killed job is incomplete and no automatic resume is supported. Worker exceptions and observed nonzero exits are recorded as `failed`; an abrupt watchdog termination may leave `running` status; a watchdog timeout writes `wall_limit_incomplete` when possible. Inspect the scheduler exit and status file; only `complete` counts. Checkpoint/status writes can be interrupted; preserve partial files for diagnosis, and use a new directory if restarting.

Substitute the verified paths, cache digest and exact checkout HEAD. These examples are individual job commands, not a scheduler submission script:

```sh
python scripts/run_calendar_lr_continuation.py --mode prefix --cache "$CACHE" --manifest-sha256 "$CACHE_SHA" --out "$PREFIX_OUT" --code-commit "$CODE_COMMIT" --wall-seconds 2640
```

After verifying `status.json` says `complete`, use its `checkpoint_sha256` as `PREFIX_SHA` and pass `$PREFIX_OUT/epoch-last.pt` to each branch:

```sh
python scripts/run_calendar_lr_continuation.py --mode cosine --cache "$CACHE" --manifest-sha256 "$CACHE_SHA" --out "$COSINE_OUT" --code-commit "$CODE_COMMIT" --wall-seconds 2640 --prefix-checkpoint "$PREFIX_OUT/epoch-last.pt" --prefix-sha256 "$PREFIX_SHA"
python scripts/run_calendar_lr_continuation.py --mode reduced --cache "$CACHE" --manifest-sha256 "$CACHE_SHA" --out "$REDUCED_OUT" --code-commit "$CODE_COMMIT" --wall-seconds 2640 --prefix-checkpoint "$PREFIX_OUT/epoch-last.pt" --prefix-sha256 "$PREFIX_SHA"
```

## Evidence and interpretation

Verify both branch identities, parent hashes and runtime; inspect finite step objectives, learning rates, gradient norms, clipping frequency, and the complete epoch/update/example counts. Retain prefix step log separately from branch step logs and keep checkpoints private. Plot fit objective and fit/select MAE, including six horizon MAEs, against updates and examples; compare epoch 15 to 25 and the first and last five-epoch movements. Report each branch's best selection epoch and whether its best post-prefix epoch improved on its prefix best. Compare the schedules descriptively and record negative results, timeout and nonfinite failures. If late fit movement persists, say so; even a small movement over this finite interval is not a general convergence proof. Repeated inspection of selection results does not establish independent uncertainty or an outlier-level diagnosis.
