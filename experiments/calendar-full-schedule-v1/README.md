# Full cosine schedule continuation

Status: **completed**; see the [verified result](../../results/calendar-full-schedule-v1/summary.md). The frozen protocol below continues the existing `none+Transformer128x4~none~none @ train:SPX-PX6-CAL-GRID5-DEC-v1` cosine trajectory from complete epoch 25 to complete epoch 60. This uses the already specified two-epoch warmup and 60-epoch cosine schedule, with no new hyperparameter or candidate. Selection patience remains disabled for the diagnostic. No additional reduced-learning-rate branch is planned.

The completed matched 25-epoch diagnostic found that the cosine branch was still improving at its boundary: fit MAE 12.44518469 bp and select MAE 6.60967713 bp at epoch 25, with the selection best at that boundary. Its parent identity is commit `a68402e7b78a1249da94c9a9996b2a077a624eec`, checkpoint SHA-256 `4c4d0a32de75b8dd6d776a5bf545ee0372119383810951f5f3d5d3e259bc556c`, and native cache SHA-256 `5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4`. This native cache is not asserted identical to the prior L4 cache.

## Frozen continuation

The entry point `scripts/run_calendar_full_schedule.py` pins all three identities above. It verifies the complete cosine status and checkpoint hash, reconstructs the parent identity using the original runner source directly from the recorded Git commit, and checks current data/model/core source hashes against the parent. It validates the native cache through the unmodified cache contract, checks identical GPU/software runtime and BF16 support, then restores model, AdamW, selection best, next order, CPU/CUDA RNG and shuffle-generator state. It checks 25 complete epochs, 1,775 updates, 3,606,100 examples and a valid next permutation. Source and commit for this extension are separately recorded. Checkpoints are trusted private inputs: PyTorch loading uses pickle.

A complete run adds 35 epochs, 2,485 updates and 5,048,540 examples, ending at epoch 60, 4,260 updates and 8,654,640 examples. The learning rate follows the original cosine to `3e-5` at the final update. Use a single one-GPU job, with scheduler wall time of 45 minutes and `--wall-seconds 2640` covering setup, validation, evaluations and output. The prior jobs' short durations do not guarantee this continuation completes within the cap. A timeout or failure is incomplete; do not infer convergence from it. No automatic resume is implemented. Use a new dedicated output directory and preserve the interrupted files.

```sh
python scripts/run_calendar_full_schedule.py --cache "$CACHE" --parent-checkpoint "$COSINE_OUT/epoch-last.pt" --out "$FULL_SCHEDULE_OUT" --code-commit "$CODE_COMMIT" --wall-seconds 2640
```

`CODE_COMMIT` must be the full current checkout HEAD; the original parent commit must be present in the checkout's Git object database. Inspect `status.json`, scheduler exit, source lineage and checkpoint hashes. A successful status reports `mode: cosine`, `epoch: 60`, the selected epoch, and no score evaluations. Logs contain only this continuation's steps; its curves include the parent history. Keep checkpoints private.

## Analysis boundaries

Fit is 2008–2015 and selection is 2016–2017. Do not construct, read or score 2018–2019 development, historical validation, or test outcomes. Report fit objective/MAE and select MAE by epoch and horizon, rates, clipping, and movement over the final five and ten epochs. Report the best selection epoch and late trajectory, including continued improvement or reversal. A small observed change across a finite interval is evidence about that interval, not proof of convergence. Do **not** compare the epoch-60 cosine checkpoint with the epoch-25 reduced branch as a causal learning-rate comparison: their exposures differ. The matched epoch-25 comparison remains descriptive, with selection reuse and correlated windows limiting inference; no independent forecast improvement follows.
