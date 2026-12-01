# Direct parsed-policy content did not improve the matched return forecast

**Adding the explicitly parsed policy fields did not improve later original-training forecasts.** This comparison bypasses the Qwen representation for those facts. Both convex heads were solved to checked numerical precision and selected using earlier data. It is a bounded negative development result, not proof that all text is uninformative.

| Frozen forecast | Later 20/30-minute MAE (bp) |
|---|---:|
| Frozen DEC price reference | 13.886058 |
| Persistence | 13.910106 |
| Price queries + metadata + extraction-availability masks | 14.050743 |
| Same inputs + parsed policy fields | 14.063282 |

The parsed-content gain relative to the matched metadata/mask head is−0.012540bp. The exploratory10-date-block95% interval is[−0.029129,0.002994]bp; the5-date-block interval is[−0.033109,0.007409]bp. These describe differences between these selected, strongly regularized fitted predictors on previously exposed development events. They are not an interval for the maximum possible information value of text.

## What was fixed

All171 original-training events are retained. Both arms receive the same selected DEC price queries/base,15 metadata features and two extraction-availability indicators. Only the augmented arm adds current lower/upper policy-rate bounds, three explicit action indicators, and changes in both bounds relative to the nearest strictly earlier available **parseable** statement. The latter can skip unparseable releases; it is not an observed expectation or a monetary-surprise measure. Missing values are zero-filled and indicated equally in both arms. Only71 documents contain the conservatively extractable current facts; the comparison does not discard the other100 events.

The price checkpoint and clock are the same as the [completed DEC reader experiment](../fed-dec-reader-train-v1/summary.md). The parsed labels come from the [numeric-content audit](../fed-numeric-content-probe-v1/summary.md), rather than a fitted semantic model. The return endpoint remains equal-instant-weighted mean20/30-minute cumulative-return MAE in basis points.

## Selection, refit and numerical checks

A deterministic trusted preprocessing step partitioned the existing original-training targets into separate early and late files. It did not score models. The subsequent selector had access only to the early target file; the late file was physically held outside its input directory during selection. This is an operational separation within this new run, not a claim that the later dates were unexposed to the project.

Fit uses70 pre2016 documents and selection uses44 from2016–2017. The candidate set was fixed to zero correction and MAE+L2 penalties1,100,10000 for each arm. Full physical support is purged across the two boundaries. Both arms select10000, then refit on all114 pre2018 events. The selected parameters, model bytes and source/input hashes are frozen in a receipt before the57 later original-training target rows are opened for evaluation.

All16 fitted horizon models pass primal/dual feasibility and gap checks. Maximum normalized primal-dual gap is3.485e-10. The target is the residual `(return − frozen-price forecast)` divided by a fixed price-fit scale; prediction adds the fitted correction back to the same base. Independent NumPy replay from the frozen parameters matches every saved forecast exactly. Neither this numerical guarantee nor the small conditional contrast establishes a population forecasting gain.

![Fixed penalty selection and later development errors](comparison.png)

## Decision and scope

This result weakens the explanation that the earlier text failure was solely caused by the embedding not exposing these explicit policy facts. It does not test all policy wording, nonlinear combinations, expectations or alternative information clocks. The strong penalty, sparse eligible facts, small number of dates, repeated development exposure and historical source/clock assumptions remain limitations. Qwen embedding vectors are not features in this comparison; its cached content-token counts only supply the existing metadata-length field.

No original validation or test cohort was read. The late training period was already used by other project experiments, and the price backbone was selected through2017. Keep this as exploratory development evidence. No unfreezing or larger fusion model is justified by this comparison; remaining information coverage and independent-confirmation issues remain open.

See [metrics](metrics.json), [selection record](selection.json), [provenance](provenance.json), and the [reproducible analyzer](analyze.py). Raw features, target partitions, labels, model coefficients and paired per-event predictions remain private.
