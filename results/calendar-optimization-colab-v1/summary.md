# Fixed-input price optimization: completed Colab attempt

**Result:** the selected aligned-MAE recipe improves exposed development MAE
by only0.005828bp (0.0558%) over TrainMedian and0.001517bp over the newly trained
SmoothL1 reference. This does not establish useful predictive advantage or
independent confirmation. Do not expand this batch/depth search from these results.

Architecture: `none+Transformer128x4~none~none`. Cohort:
`SPX-PX6-CAL-GRID5-DEC-v1`, with35 historical OHLC bars and six cumulative-return
targets at5/10/15/20/25/30 minutes. Fit/select/development score contain
144,244/36,032/24,855 windows. The score period,2018–May2019, was previously
exposed; original validation and test are not evaluated here.

| Frozen forecast | Development mean MAE (bp) |
|---|---:|
| Selected MAE Transformer | 10.433961 |
| Fresh SmoothL1 Transformer | 10.435478 |
| TrainMedian | 10.439788 |
| Persistence | 10.449489 |

All seven predeclared candidates completed, passed the frozen candidate checks,
and were selected using2016–17 only. The selected recipe is `b2048-lr3e4-mae`,
with checkpoint at epoch5 and15 completed epochs/1,065 updates. Full-batch arms
received24/29 updates; other minibatch arms324–1,349. Those unequal exposures
and selection stopping prevent a pure batch-size or convergence claim. Training
error continued falling after selection in some arms while selection worsened.
The high-rate full-batch arm clipped87.5% of updates.

See [all seven curves and diagnostics](analysis.md), [aggregate metrics](metrics.json),
[provenance](provenance.json), and the [committed JSON/CSV evidence](evidence/).
The [analysis source](analyze.py) regenerates the aggregate metrics and figures
without private data or a GPU. All seven metric-file hashes and the winner rule
were independently checked after recovery. No paired uncertainty interval has
been calculated for this new comparison; no significance claim is made.

![Small MAE differences from TrainMedian; no confidence intervals.](selection-and-development.png)

Execution used one native-BF16 L4. Training code was pinned to
`bef0b4a58f855611965e5b90f91ee5ab438b1a2a`, and the native cache manifest to
`dadec491cf43ff4345d2b02cf6fe783220eaa09dcc72b42b8e406560ff84e567`.
The controller completed in1,492.78 seconds; this excludes earlier environment
setup and is not a billing statement. The aggregate artifact was recovered
from private W&B after runtime release. One actual checkpoint was separately
downloaded and loaded with matching code/cache metadata (epoch19,1,349 updates).

[W&B session](https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset/runs/a1faf87d466451e79a046b51)
uses campaign group `gsf-colab-20261130-l4-v1`. Per-recipe checkpoint IDs are
`sha256(campaign + "\0" + recipe)[:24]`, artifact `<id>-checkpoint:latest`.
Raw prices, text and per-example predictions are absent from this public pack.
Private checkpoints remain in W&B. This aggregate backup is not a private
prediction backup.

Next: complete the same-hardware raw/default text-framing diagnostic, preserving
training-only input boundaries; retain the final selection/refit and independent
confirmation requirements. Incremental text value remains unestablished.
