# Fed strict-calendar price parity: labels preserved, historical inputs change

Completed, owner Nicole, source `bddf2549a2e692e2a4c780f2e0f59cc9a22a9dcf`.
All171 training and149 validation candidate text documents are retained in the
new `FED-PX6TX-ALL-CAL-REL5-EMB-v1` cohort. Strict-calendar price histories
change for26 train and53 validation documents. The original20/30minute targets
are exactly equal in the local numerical environment; full-support intersections
between train and validation are zero. No forecaster was fitted or scored.

| Split | Documents retained | Instants / dates | Changed35bar histories |
|---|---:|---:|---:|
| Train | 171/171 | 167/165 | 26 |
| Validation | 149/149 | 139/125 | 53 |

Maximum absolute difference in normalized OHLC history is49.0104bp(train) and
144.9912bp(validation). These are input differences, not forecast improvements.
Historical timestamp changes occur in the same26/53 rows. The new cohort reuses
exactly the dense EMB make_clock_cohort implementation:35 legal bars before the
origin anchor,10000log(OHLC/last_observed_Close), six+5..30minute cumulative
Close returns and actual UTC bar-end PE. Last observed-bar offsets range−1055
to−5minutes, preserving real overnight gaps rather than assigning−5 to all rows.
No row is dropped; every document identity/cutoff/type is checked against frozen
alignment and text inputs. Duplicated release instants remain distinct texts,
without creating independent price information.

![Retained documents and changed historical windows in the new price cohort.](price-parity.png)

The source price, alignment and JSONL hashes are fixed. Numeric prices are
bounded at the final permitted validation target. Strict union support requires
42 consecutive expected calendar bars, intraday targets and partition-contained
history/targets. New5/10/15/25minute labels are audited development labels; only
20/30minute endpoints have prior text-return comparisons. No final-test labels
were constructed. Bar-start ET remains inferred rather than vendor-confirmed.
Two endpoint-mapping/nonfinite tests passed; private caches preserve inputs,
PE, six labels and IDs for later extraction. [Metrics](metrics.json),
[provenance](provenance.json) and [protocol](../../experiments/fed-calendar-price-parity-v1/README.md)
retain exact controls. This parity check does not show predictive improvement;
old forecasts from different histories cannot be used as a paired baseline.
