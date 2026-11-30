# Pretrained tiny reference trails simple price references

Scoring cohort: `SPX-PX6-CAL-GRID5-DEC-CTX512-v1`; the integration label does not change the frozen membership or support.


Completed CPU development comparison, owner Nicole, frozen source `001ce2ae9d22fd245935ef7fe4e34f9b67a6248f`. On the same 512-support population, Chronos-Bolt tiny with 512 observed Close bars has lower mean six-horizon error than with 35 in all three periods, but both versions have higher error than Persistence, fit-only TrainMedian and the previously selected Ridge in every period. This is evidence about these fixed packages on exposed development dates; it does not establish a general pretrained-model limit or attribute a difference to pretraining.

![Mean six-horizon absolute errors for five matched forecasts in the three development periods; both Chronos contexts have higher error than all three simple references.](mae-by-fold.png)

## Matched MAE

Basis points; six-step cumulative log-return MAE. Both pretrained histories use the same 512-bar eligible anchors.

| Period | Windows / dates | Persistence | TrainMedian | Ridge | Bolt 35 | Bolt 512 |
|---|---:|---:|---:|---:|---:|---:|
| outer2014_15 | 35633 / 498 | 8.5248 | 8.5191 | 8.5372 | 9.6775 | 9.2993 |
| outer2016_17 | 35152 / 491 | 6.4963 | 6.4826 | 6.5117 | 7.4524 | 7.0181 |
| outer2018_19 | 23975 / 336 | 10.4394 | 10.4313 | 10.4527 | 11.8147 | 11.1848 |

All six horizons are reported here and in [metrics.json](metrics.json).

| Period | Forecast | +5 | +10 | +15 | +20 | +25 | +30 |
|---|---|---:|---:|---:|---:|---:|---:|
| outer2014_15 | Ridge | 4.6808 | 6.7326 | 8.2133 | 9.4526 | 10.5688 | 11.5754 |
| outer2014_15 | TrainMedian | 4.6816 | 6.7235 | 8.1946 | 9.4312 | 10.5376 | 11.5460 |
| outer2014_15 | Persistence | 4.6823 | 6.7259 | 8.1988 | 9.4370 | 10.5474 | 11.5573 |
| outer2014_15 | ChronosBoltTiny-35 | 5.2436 | 7.4626 | 9.2134 | 10.7282 | 12.0890 | 13.3280 |
| outer2014_15 | ChronosBoltTiny-512 | 5.5663 | 7.4642 | 8.9244 | 10.2017 | 11.3139 | 12.3254 |
| outer2016_17 | Ridge | 3.5657 | 5.1072 | 6.2888 | 7.2254 | 8.0577 | 8.8255 |
| outer2016_17 | TrainMedian | 3.5619 | 5.0930 | 6.2638 | 7.1878 | 8.0143 | 8.7751 |
| outer2016_17 | Persistence | 3.5637 | 5.0984 | 6.2751 | 7.2041 | 8.0351 | 8.8017 |
| outer2016_17 | ChronosBoltTiny-35 | 4.0346 | 5.7368 | 7.1068 | 8.2761 | 9.3043 | 10.2558 |
| outer2016_17 | ChronosBoltTiny-512 | 4.1910 | 5.5977 | 6.7585 | 7.7071 | 8.5408 | 9.3132 |
| outer2018_19 | Ridge | 5.7828 | 8.2132 | 10.0633 | 11.5662 | 12.9209 | 14.1699 |
| outer2018_19 | TrainMedian | 5.7765 | 8.1986 | 10.0432 | 11.5471 | 12.8943 | 14.1282 |
| outer2018_19 | Persistence | 5.7781 | 8.2031 | 10.0502 | 11.5538 | 12.9068 | 14.1444 |
| outer2018_19 | ChronosBoltTiny-35 | 6.4326 | 9.1130 | 11.2825 | 13.1114 | 14.7381 | 16.2108 |
| outer2018_19 | ChronosBoltTiny-512 | 6.6528 | 8.9164 | 10.7265 | 12.2686 | 13.6467 | 14.8980 |

## Exploratory paired date-block intervals

Gain = first MAE minus second MAE in bp, positive favors the second. These are additional exploratory diagnostics fixed before forecast outputs were read, not part of the original experiment preregistration. Circular contiguous 5- and 10-date blocks, 2,000 resamples, seed 23; resample dates and include all windows on sampled dates, with paired differences across the same windows and six horizons. Percentile 95% intervals are unadjusted for multiple comparisons.

| Period | First → second | Gain | 5-date CI | 10-date CI |
|---|---|---:|---:|---:|
| outer2014_15 | ChronosBoltTiny-35 → ChronosBoltTiny-512 | 0.3781 | [0.2812, 0.4793] | [0.2845, 0.4818] |
| outer2014_15 | Persistence → ChronosBoltTiny-35 | -1.1527 | [-1.2813, -1.0331] | [-1.3008, -1.0189] |
| outer2014_15 | TrainMedian → ChronosBoltTiny-35 | -1.1584 | [-1.2875, -1.0359] | [-1.3128, -1.0313] |
| outer2014_15 | Ridge → ChronosBoltTiny-35 | -1.1402 | [-1.2690, -1.0230] | [-1.2912, -1.0119] |
| outer2014_15 | Persistence → ChronosBoltTiny-512 | -0.7746 | [-0.8661, -0.6832] | [-0.8852, -0.6755] |
| outer2014_15 | TrainMedian → ChronosBoltTiny-512 | -0.7802 | [-0.8700, -0.6938] | [-0.8927, -0.6771] |
| outer2014_15 | Ridge → ChronosBoltTiny-512 | -0.7621 | [-0.8536, -0.6754] | [-0.8733, -0.6558] |
| outer2016_17 | ChronosBoltTiny-35 → ChronosBoltTiny-512 | 0.4343 | [0.3498, 0.5258] | [0.3443, 0.5444] |
| outer2016_17 | Persistence → ChronosBoltTiny-35 | -0.9561 | [-1.0814, -0.8443] | [-1.1093, -0.8232] |
| outer2016_17 | TrainMedian → ChronosBoltTiny-35 | -0.9698 | [-1.0925, -0.8578] | [-1.1238, -0.8329] |
| outer2016_17 | Ridge → ChronosBoltTiny-35 | -0.9407 | [-1.0645, -0.8319] | [-1.1035, -0.8064] |
| outer2016_17 | Persistence → ChronosBoltTiny-512 | -0.5217 | [-0.5930, -0.4453] | [-0.6050, -0.4410] |
| outer2016_17 | TrainMedian → ChronosBoltTiny-512 | -0.5354 | [-0.6079, -0.4668] | [-0.6188, -0.4566] |
| outer2016_17 | Ridge → ChronosBoltTiny-512 | -0.5063 | [-0.5822, -0.4321] | [-0.5917, -0.4289] |
| outer2018_19 | ChronosBoltTiny-35 → ChronosBoltTiny-512 | 0.6299 | [0.4888, 0.7747] | [0.4870, 0.7873] |
| outer2018_19 | Persistence → ChronosBoltTiny-35 | -1.3753 | [-1.5531, -1.2015] | [-1.5987, -1.1839] |
| outer2018_19 | TrainMedian → ChronosBoltTiny-35 | -1.3834 | [-1.5729, -1.2222] | [-1.5962, -1.1876] |
| outer2018_19 | Ridge → ChronosBoltTiny-35 | -1.3620 | [-1.5380, -1.1981] | [-1.5695, -1.1756] |
| outer2018_19 | Persistence → ChronosBoltTiny-512 | -0.7455 | [-0.8617, -0.6366] | [-0.8800, -0.6195] |
| outer2018_19 | TrainMedian → ChronosBoltTiny-512 | -0.7535 | [-0.8711, -0.6460] | [-0.8920, -0.6353] |
| outer2018_19 | Ridge → ChronosBoltTiny-512 | -0.7321 | [-0.8476, -0.6268] | [-0.8647, -0.6183] |

## Support, execution and limits

The original DEC anchors are restricted to contiguous expected XNYS j−511 through j+6 support, fully within each score period with six future targets in the same session. Excluded windows were 440, 880 and 880, respectively; selection uses timestamps/support only. All saved baseline anchors matched and maximum difference between reconstructed and saved targets was 0.0 bp. The 512 inputs treat trading observations as sequential steps across nontrading gaps, not regular wall-clock steps; no calendar covariate is provided. The DEC anchor is assumed visible at bar end and vendor timestamp semantics remain unconfirmed.

The 0.5 forecast for each of six direct future prices is converted to 10000 × log(forecast / visible anchor Close); nonpositive or nonfinite values cause failure, without clipping. The frozen 2024 checkpoint may contain financial history or later information; its exact training inventory and cutoff are not established. Both pretrained arms use Close alone; Ridge uses 35 OHLC bars and its earlier expanding-fit history, and TrainMedian is fit-only. The paired contrasts combine differences in training, input content and context, so they do not isolate pretraining. All periods were previously used for development; no original validation or market test labels were calculated.

Two CPU threads, batch 64, wall time 397.62 seconds; no fine-tuning or parameter selection. The [protocol](../../docs/PRETRAINED_PRICE_REFERENCE.md), [provenance](provenance.json) and [metrics](metrics.json) retain fixed settings and all results. Private per-window predictions remain private.

## Aggregate reproducibility

The post-run [analysis script](../../scripts/analyze_pretrained_price_reference.py) accepts the private prediction directory and writes a new output directory, refusing to overwrite an existing one. It needs NumPy and does not load prices or invoke a model:

```sh
python scripts/analyze_pretrained_price_reference.py --private-dir /path/to/private-forecasts --out /path/to/new-output
```

The [frozen analysis protocol](protocol.json) specifies the RNG order and comparison method. Using the original private forecasts, the public script exactly reproduced every reported mean and six-horizon MAE, all 21 paired gains and their 5/10-date intervals, and the matched counts. It parameterizes the original post-run analysis and recomputes aggregate MAE directly from forecasts; the bootstrap formulas and iteration order are unchanged. The original analysis script hash and the public analysis script hash are separately recorded in [provenance](provenance.json). Prediction source commit `001ce2ae9d22fd245935ef7fe4e34f9b67a6248f` predates this public analysis script and does not contain it.
