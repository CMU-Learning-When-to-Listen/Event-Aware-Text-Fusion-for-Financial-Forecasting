# Multiscale price development protocol

`calendar-multiscale-reference-v1` asks whether longer price history adds to the
existing 167-feature package for Ridge, under identical decision clock and support.
For each anchor, use the current session and preceding 19 XNYS sessions, from
the first expected bar of the oldest session through the decision bar and six
intraday target bars. Calendar ordinal continuity is mandatory; a missing bar
excludes the window. No fixed number of bars per session is assumed. The full
20-session history and targets must lie inside each fold. Original validation
and test prices are not converted to numeric values. The timestamp convention
(bar starts in New York time) remains an unverified inference.

The 167 short features are exactly the previous package. Nine added features
are defined on the current and previous 0, 4, and 19 sessions respectively:
log return from the oldest session's first bar open to the decision close; RMS
of adjacent close log changes entirely inside the window; and max high minus min
low in log basis points. The RMS includes overnight changes and excludes the
change into the first bar. Time of day and weekday already appear in short167.
The feature package is not a component attribution. All features use information
available by the decision clock.

On each of three expanding old-train development folds, fit separate scalers on
fit only; choose alpha 1, 100, or 10000 using inner-select six-horizon MAE,
with no select refit. Recompute both Ridge arms and fit-only per-horizon median,
weekday-by-half-hour CalendarMedian with count fallback, and zero on the exact
same cohort. Report all periods and 5/10-date circular paired-block bootstrap
intervals (2000, seed 23), unadjusted and exploratory. The primary comparison
is multiscale versus short167 Ridge; both versus the median are secondary.
The previous scores cannot be compared directly because the support changes.
All periods have been used for project development, not independent tests.
Protocol and source hashes were written to private storage before price loading.
No GBDT was run in this Ridge-first task.
