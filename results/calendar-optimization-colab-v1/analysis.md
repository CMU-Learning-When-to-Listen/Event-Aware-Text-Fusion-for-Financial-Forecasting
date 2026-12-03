# Recovered price optimization package: aggregate analysis

Seven predeclared recipes of `none+Transformer128x4~none~none @ train:SPX-PX6-CAL-GRID5-DEC-v1` completed the inner selection screen. On the 36,032-window selection fold, the fixed rule chose `b2048-lr3e4-mae` at 6.618766 bp mean six-horizon MAE. The fixed TrainMedian and Persistence scores were 6.626303 and 6.638034 bp. The selection fold chose both epoch and recipe; these differences are descriptive and have no paired confidence intervals.

| Recipe | Objective | Epochs / updates | Selected epoch | Select MAE (bp) | Clipped updates |
|---|---|---:|---:|---:|---:|
| b144244-lr1e3 | SmoothL1 | 24 / 24 | 14 | 6.648609 | 21 / 24 (87.50%) |
| b144244-lr3e4 | SmoothL1 | 29 / 29 | 19 | 6.628316 | 8 / 29 (27.59%) |
| b2048-lr1e3 | SmoothL1 | 19 / 1,349 | 9 | 6.624466 | 26 / 1,349 (1.93%) |
| b2048-lr3e4 | SmoothL1 | 19 / 1,349 | 9 | 6.623491 | 20 / 1,349 (1.48%) |
| b2048-lr3e4-mae | MAE | 15 / 1,065 | 5 | 6.618766 | 71 / 1,065 (6.67%) |
| b8192-lr1e3 | SmoothL1 | 19 / 342 | 9 | 6.625017 | 14 / 342 (4.09%) |
| b8192-lr3e4 | SmoothL1 | 18 / 324 | 8 | 6.626344 | 20 / 324 (6.17%) |

Clipping counts use recorded pre-clip gradient norm greater than the fixed 1.0 threshold. Every logged optimizer objective, gradient norm, learning rate and time value, and every numeric learning-curve value, was finite; this does not independently audit unlogged tensors. The MAE arm's gradient norm p95/max were 1.11/8.32 versus 0.56/4.91 for its same-batch, same-rate SmoothL1 reference. These are whole-run gradient summaries, not a direct attribution of gradients to individual outliers. Fixed global scaling and identical horizon weighting are specified in the recipe; the changed loss also changes gradient scale, so clipping differences are not a clean measure of outlier influence.

The full-batch arms made one update per epoch (24 and 29), versus 324–342 for batch 8,192 and 1,065–1,349 for batch 2,048. All stopped on select patience. After the selected epoch, the selected MAE recipe's fit MAE fell from 12.57259 to 12.56617 bp, while selection MAE rose from 6.61877 to 6.62393 bp; fit TrainMedian was 12.59116 bp. The higher-rate batch-2,048 SmoothL1 arm's fit MAE fell from 12.56541 to 12.44944 bp while selection MAE rose from 6.62447 to 6.65668 bp. These show continued fit movement without selection improvement, not proof of convergence. At stopping the learning rate remained 60%–89% of its peak across recipes; this screen does not establish behavior after a substantial late reduction. Batch, learning rate, objective and update budget affect the recipes, and full-batch training received far fewer updates.

On the **previously exposed** 24,855-window development-score fold, the frozen winner scored 10.433961 bp, the fresh SmoothL1 reference 10.435478, TrainMedian 10.439788 and Persistence 10.449489. The winner's differences from the fresh reference and TrainMedian were 0.001517 and 0.005828 bp respectively. No independent confirmation, paired confidence interval or significance conclusion follows; overlapping windows and recipe/checkpoint selection further limit interpretation. Original validation and market test were not scored by this package, according to the recovered metrics.

![Selection and development MAE differences from fixed TrainMedian, with no confidence intervals.](selection-and-development.png)

![Fit MAE difference from TrainMedian against updates, examples and optimizer-step time. The vertical axis is clipped to show late behavior.](fit-progress.png)

**Acceptance assessment for review:** B04's bounded planned comparison and update/example/optimizer-time curves are available, with the unequal-update caveat. B05's fixed aligned MAE comparison and gradient/clipping diagnostics are available; the limited outlier evidence above should remain explicit. B04 supports bounded execution acceptance, not a general optimization or predictive-success claim. B05 remains partial because individual outlier influence has not been isolated. B06 remains partial for convergence: fixed-constant and train/select curves, clipping and recorded learning-rate progression are available, but long-run progress after substantial learning-rate reduction, outlier-resolved diagnostics and independent uncertainty remain unresolved. No further tuning is implied.

Reproduce from the repository root with the committed aggregate-only evidence package (no raw predictions or labels are needed):

```sh
python results/calendar-optimization-colab-v1/analyze.py \
  --input results/calendar-optimization-colab-v1/evidence \
  --out results/calendar-optimization-colab-v1
```

[Metrics and source hashes](metrics.json) and [analysis source](analyze.py) preserve the calculations. The analysis verifies the seven metric hashes against the frozen choice and checks the winner rule; it does not reproduce training or independently verify the saved checkpoints. No GPU or network was used for this analysis.
