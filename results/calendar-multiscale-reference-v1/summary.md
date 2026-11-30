# Longer history gives small, inconsistent Ridge improvements

Scoring cohort: `SPX-PX6-CAL-GRID5-DEC-MS20S-v1`; the integration label does not change the frozen membership or support.


On the same strictly purged 20-session support, the multiscale feature package
improves short167 Ridge by 0.01242 and 0.00456 bp in the first two development
periods; the third estimate is −0.00240 bp and its interval includes zero. Both
Ridge arms have higher MAE than fit-only TrainMedian in all three periods. This
is not evidence of a consistent advantage over the constant reference, nor a
component-level effect or independent confirmation.

Mean six-horizon cumulative-return MAE in bp; gain is short MAE minus multiscale
MAE, with exploratory paired 10-date-block 95% intervals.

| Development period | Fit / select / score windows | TrainMedian | CalendarMedian | Zero | Short167 Ridge | Multiscale Ridge | Multiscale gain [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| outer2014_15 | 68,148 / 34,560 / 34,740 | 8.54011 | 8.58765 | 8.54616 | 8.56749 | 8.55507 | +0.01242 [+0.00564, +0.01956] |
| outer2016_17 | 104,076 / 34,740 / 33,300 | 6.09290 | 6.12146 | 6.10603 | 6.12551 | 6.12095 | +0.00456 [+0.00003, +0.00906] |
| outer2018_19 | 140,184 / 33,300 / 22,189 | 10.58242 | 10.59051 | 10.58994 | 10.60987 | 10.61227 | -0.00240 [-0.01078, +0.00516] |

![Multiscale versus short Ridge paired gain in three development periods, with 10-date-block confidence intervals.](paired-gains.png)

The 20-session support excludes boundary-adjacent windows and any window with
missing expected bars. Missing-support exclusions in the three score periods
are 0, 1,434, and 1,368 windows, respectively; fit/select counts and date counts
are in [audit.json](audit.json). This changes the evaluated population and its
error scale, so old aggregate scores must not be used as a matched comparison.
All fit/select/score supports and outer score supports are disjoint. Ridge
alpha 10000 was selected in both arms in all folds, using inner select only.
Each fit has separate fit-only scaling; no scoring-period choice or refit.

All dates are previously exposed development, with overlapping expanding
training sets and correlated windows. Intervals are unadjusted exploratory
circular resampling of dates, not independent-test uncertainty. The data source
is one SPX cash series, not 500 equities. Inferred price bar timestamps remain
unverified. No original validation/test numeric OHLC or labels were used.
The nine added features form a package and do not isolate individual effects.
No GBDT was run. [Protocol](../../docs/CALENDAR_MULTISCALE_REFERENCE.md),
[metrics](metrics.json), [frozen configuration](protocol.json), and
[provenance](provenance.json) retain details; raw rows and per-window forecasts
are not published.
