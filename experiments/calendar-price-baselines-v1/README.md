# Calendar price baselines: fixed development protocol

Owner Nicole. Completed November 28, 2026; both clocks exited0.
See the [verified result](../../results/calendar-price-baselines-v1/summary.md).
Runner: `scripts/run_calendar_price_baselines.py`.

Runtime source31c642dd92644e6ecfc3818c68f7aa89529052f8. A private namespace
bootstrap skipped unrelated optional GSFuse package initialization blocked by
local iCloud placeholders; actual fold builder/Transformer/runner source was
unchanged. The earlier blocked attempt produced no fit or result. Local NumPy1
versus remote NumPy2 changes recomputed Transformer-reference targets by at most
2.84e-14bp; anchors/support match exactly and targets agree within1e-12bp.

Run each clock separately: `--clock decision` uses `SPX-PX6-CAL-GRID5-DEC-v1`;
`--clock embargo` uses `SPX-PX6-CAL-GRID5-EMB-v1`. Comparisons require the same
clock and cohort. The existing strict price loader is called with `upper=TRAIN_END`.
The runner reuses `run_calendar_clock_pair.build_folds`, including union-support
purging, fixed 2016/2018 boundaries and cross-fold shared-bar checks. Required
window counts are fit 144,244 / select 36,032 / score 24,855 for each clock.
All folds lie in the original training era. Score is development evaluation,
not a final or independent test; original validation and market test are not scored.

Features are only 140 flattened OHLC-history values (35 history bars × 4 channels).
StandardScaler means/variances are fitted only on fit and reused for select/score.
No text, calendar metadata or extra indicators enter the estimators.

- `trainMedian`: fit-only median return independently at each horizon.
- `Persistence`: zero return at every horizon.
- `none+Ridge~none~none`: fit three candidates with alpha 1, 100, 10,000.
  Choose only by select MAE averaged equally over 5/10/15/20/25/30 minutes;
  ties choose smaller alpha. Keep the chosen fit-trained estimator without refit.
  Ridge training minimizes squared error with L2 regularization; MAE is the
  candidate selection metric.
- `none+GBDT~none~none`: one HistGradientBoostingRegressor per horizon,
  max_iter=100, max_leaf_nodes=15, min_samples_leaf=50,
  l2_regularization=1, learning_rate=0.1, early_stopping=False.
  Its default loss is squared_error: this is not MAE-optimized training.
  These settings are fixed, with no score-based selection and no random internal
  early-stopping split. Other defaults and the installed sklearn version are recorded.

Thread pools are limited to four. After all estimator/alpha choices are fixed,
evaluate score once per baseline. Score metrics cannot change configuration.
Outputs include fit/select/score per-horizon and mean MAE (bp) and MSE (bp²),
Ridge candidate fit/select metrics, chosen alpha, config/audit, fit median,
scaler hash, runtime and artifact checksums. Private outputs include serialized
weights/scaler and score anchor times, truth and baseline predictions; keep these
outside public Git. Overlapping windows are correlated.

Post-fit diagnostics, specified before reading saved score predictions, use
anchor year, decision time (anchor+5minutes) before11:00/11:00–14:00/14:00onward
ET, and past-volatility terciles. Past volatility is RMS of close increments
between observed adjacent five-minute bars only, excluding overnight gaps;
tercile thresholds fit only on fit, separately by clock. These are descriptive
groups with no candidate selection or retraining based on score. Paired
uncertainty uses2,000 circular5/10-date-block bootstrap resamples, equal window
weights and six-horizon mean error differences; contrasts are unadjusted and
conditional on this development protocol.

```sh
python scripts/run_calendar_price_baselines.py --clock decision \
  --prices LOCAL_PRICE_CSV --out NEW_PRIVATE_OUTPUT --code-commit EXACT_COMMIT
# Run embargo separately with a distinct, nonexistent output directory.
```

Small fixture checks (no full price loading or training campaign):

```sh
python -m unittest discover -s tests -p test_calendar_price_baselines.py
```
