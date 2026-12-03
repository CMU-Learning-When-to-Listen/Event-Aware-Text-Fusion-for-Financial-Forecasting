# Full-refit text-content controls

The frozen joint `Qwen3-Embedding-0.6B(frozen)+DistributionTransformer128x4(frozen)~EventTokenTail2~BoundedResidualQuantiles` was evaluated on 149 previously exposed development documents with real text, then with valid current and past semantic vectors zeroed while retaining slots, masks, ages, metadata and prices. A second intervention replaced current semantic vectors with an earlier same-type document of equal chunk count; 142 documents had a match, and their past branch was unchanged. This is a fixed-checkpoint sensitivity, not a new trained model or independent confirmation.

| Paired contrast | Documents / dates | Real MAE | Intervention MAE | Real gain | 5-date 95% CI | 10-date 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Real vs semantic-zero | 149 / 125 | 20.1920 | 20.1634 | −0.0286 | [−0.0726, 0.0154] | [−0.0702, 0.0126] |
| Real vs past-only donor | 142 / 121 | 19.9644 | 19.9532 | −0.0112 | [−0.0360, 0.0158] | [−0.0356, 0.0132] |

Values are basis points, equal mean 20/30-minute median MAE with inverse-document-count-per-release-instant weights; gain is intervention MAE minus real MAE, so positive favors real text. The 142-row real MAE uses the same matched subset and original weights, renormalized within the subset. Both interval choices cross zero, so these exposed-development controls do not establish a reliable advantage for real text. They do not establish that the text is useless.

The true-content Text and Metadata median and quantile predictions exactly replayed the full-refit frozen predictions. The separately trained joint Metadata reference was elementwise unchanged across all three conditions, verifying this intervention preserved its token structure. All predictions were frozen before the existing development labels were opened under a new campaign-local scoring guard. The public aggregate metrics and intervals were independently recomputed from the private prediction and label files. No original score marker was changed.

Donors are selected without outcomes from the 320 available train/development documents: same event type and chunk count, strictly earlier release and cutoff, and release plus five minutes strictly before the target cutoff. The seven unmatched documents are excluded only from the donor contrast; no repeated or interpolated chunks are used. The historical source versions and availability times are not independently certified. The receiver's metadata and ages remain fixed, so donor replacement tests prediction sensitivity rather than a realistic historical document or causal news value. The 149 outcomes were repeatedly exposed; bootstrap intervals are exploratory and have no multiplicity adjustment.

![Paired real-text gains and 10-date block intervals](figure.png)
