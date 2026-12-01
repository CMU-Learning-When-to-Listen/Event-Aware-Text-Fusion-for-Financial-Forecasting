# B05 fit-only loss-influence diagnostic

**Status:** prepared, not executed. Owner: Nicole. Run on one H200 on Nicole's personal GPU resource with a 15-minute whole-process watchdog. This is a descriptive diagnostic, not a training run, selection procedure, or forecast comparison.

Use the pinned full-60 cosine checkpoint `3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a` (completed epoch 60, selected `best_model` epoch 25, source commit `876531482b5981134c059453b76a742046cf60be`) and native cache manifest `5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4`. The entrypoint checks these identities and validates only fit files and fit-derived scales; it does not load select arrays or any later cohort. Fit is 144,244 windows in 2008–2015. Supply the committed diagnostic checkout SHA and new output directory:

```sh
python scripts/audit_price_loss_influence.py --cache "$CACHE_DIR" --checkpoint "$CHECKPOINT" --out "$NEW_OUTPUT_DIR" --code-commit "$DIAGNOSTIC_COMMIT"
```

At fixed weights, calculate each window's gradient of the shared final readout weight and bias for the original per-horizon RMS-normalized SmoothL1 and aligned MAE (raw-bp MAE divided by mean fit target RMS); each averages the six horizons. Compute readout norms and cosine across all fit windows, losses and target magnitudes, quantiles and Pearson associations, overall and by year. Stratify by fit-population target-magnitude percentiles (50, 90, 99) and report each stratum’s share of summed individual gradient norms. This norm mass is not a net batch gradient: cancellation matters. Compute full-parameter gradient norms and cosine on exactly 128 evenly spaced indices per fit calendar year, including endpoints, selected solely from timestamps before examining loss or gradient values. Full-parameter results describe that sample only. No optimizer or parameter updates occur.

The execution uses FP32 eval with dropout and TF32 disabled; original training used BF16 autocast and dropout. Results characterize local gradients at one checkpoint, not the training trajectory, causal influence, generalization, or outcome improvement. Cosines use an epsilon denominator for zero gradients. MHA fastpath is disabled, though no-grad and autograd may still use different kernels. `status.json` distinguishes complete, failure, and watchdog termination; only a complete result contains the entire analysis. Record runtime, summary, code commit and limitations when reporting. A private NPZ retains per-window scalars, years, sample indices, and sampled full-parameter metrics for independent CPU recomputation; publish its hash only, not its rows. Keep private cache, checkpoint and execution paths out of public records.

Local focused verification: `python -m pytest -q tests/test_price_loss_influence.py`. Synthetic tests check both readout formulas against per-window autograd and check the sampling rule; they do not verify GPU throughput or this checkpoint's outputs.
