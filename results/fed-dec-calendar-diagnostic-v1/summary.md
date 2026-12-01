# Calendar reference and residual diagnostics on exposed DEC events

A frozen fit-only calendar reference was replayed on the same 57 already-exposed original-training development documents as the selected `none+Transformer128x4(frozen)~none~PriceResidualMLP32` (`PriceOnly`) reader in [fed-dec-reader-train-v1](../fed-dec-reader-train-v1/summary.md). `CalendarMedian` achieved 13.848730 bp MAE versus 13.823501 bp for `PriceOnly`, a 0.025229 bp descriptive difference. These documents selected the `PriceOnly` stopping point and are not independent confirmation. This small gap does not establish a price or text improvement.

The endpoint is the equally averaged 20- and 30-minute cumulative-return MAE; documents sharing a release instant share total weight one. There are 57 documents, 56 release instants, and 55 dates.

| Forecast | MAE (bp) | Mean signed residual (bp) |
|---|---:|---:|
| CalendarMedian | 13.848730 | -0.947212 |
| PriceOnly | 13.823501 | -1.051326 |
| FrozenPrice | 13.886058 | -0.962177 |
| Persistence | 13.910106 | -1.278364 |
| DenseTrainMedian | 13.867715 | -0.718945 |

![Saved comparison table on selected, exposed event development data](comparison-table.png)

The parent independently reran both the calendar replay and grouping programs;
both aggregate JSON files reproduced byte for byte. The table image is generated
from those saved metrics by [plot.py](plot.py).

Signed residual is forecast minus observed return, averaged across the two horizons. `CalendarMedian` was already fit on 144,244 dense DEC windows from 2008–2015, with weekday × 30-minute cells and time-only/global fallback for cells with fewer than 50 windows. It was not refit or tuned here. The frozen dense price reference `none+Transformer128x4~none~none` was fit on 2008–2015 and checkpoint-selected on 2016–2017; `PriceOnly` was fit on events before 2018 and selected on these later events. These are different training histories, so the table is a forecast comparison, not a single-factor causal experiment.

For all 57 event anchors, replay exactly reproduces the saved dense `CalendarMedian` forecast (maximum difference 0 bp). The code verifies cache and estimator fingerprints, fit-window count, median, the saved development event-ID digest, target alignment and release-instant weights. Anchor timestamps denote bar starts and the decision is five minutes later under the source convention; the supplier's label semantics remain unverified. Only the saved dense timestamps and forecasts were accessed in replay, not the dense target array. No original validation or test outcomes were opened.

[Additional groups](groups.json) describe selected forecasts and residuals by year, release time, event type and trailing decision-time price volatility. A volatility cut of 19.9214 bp was fit on 110 unique training instants using the root sum of squares of 12 consecutive five-minute close changes; seven development documents had a gap in that history. Selected `PriceOnly` MAE was 8.9612 bp for 30 documents at or below the cut and 21.5108 bp for 20 above; corresponding frozen-price values were 8.4982 and 22.6036 bp. Those small, overlapping and multiply examined groups are descriptive. Do not choose events or a model from them. Inverse-instant weights are preserved within subgroups; a release instant shared by event types can carry fractional group weight. Release-time metadata is a clock proxy, not verified historical document availability.

Historical publication versions, price clock, independent cohort and confirmation remain open. A04 is complete within its bounded diagnostic acceptance; this is not an independent confirmation or text-value finding. [Calendar replay code](run.py), [calendar metrics and hashes](metrics.json), and [grouping code](groups.py) require the retained private source artifacts; they do not publish event-level data.
