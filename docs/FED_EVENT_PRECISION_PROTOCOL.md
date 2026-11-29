# Training-era event precision and confirmation feasibility

`fed-event-precision-v1` answers A05/GateD planning questions, not text efficacy.
Only TRAIN files of `FED-PX6TX-ALL-CAL-REL5-EMB-v1` are accepted. Existing three
expanding purged folds and already-selected Ridge alpha10000 remain fixed.
Price+metadata, full text and past-change text are reconstructed with the original
implementation; scalar fold metrics must match the published reference. No
validation/test inputs, new architecture or hyperparameter selection are permitted.

Save per-event forward predictions privately because earlier runs retained only
aggregate training-fold errors. Report document/instant/date/type/year coverage,
and per-fold plus secondary pooled paired-error precision. Multiple instruments
or overlapping price windows do not create new independent announcements.

Fixed planning settings: equal-instant weighting,5000 circular bootstrap draws,
5/10 consecutive **event-date** blocks, a two-sided95% basic interval and80%
probability of a positive lower endpoint. The provisional effect is1% of the
fixed development price+metadata MAE; it is not a profitability threshold.

Let e* be resampled paired mean minus its observed value. Under the explicitly
hypothetical location-shift model, future mean gain delta leaves this noise shape
unchanged. The minimum detectable gain is q97.5(e*)−q20(e*). At that shift, about
80% of resampled lower endpoints delta+e*−q97.5(e*) are positive. Degenerate gains
return an uninformative status, never a meaningful zero detectable effect.

These quantities are conditional sensitivity scenarios. Previously selected
hyperparameters, few event-date blocks, unseen regimes, retraining uncertainty,
new assets and changing event composition limit transfer. Per-fold comparisons
expose sensitivity to time; pooled results cannot certify future power or a
universal sufficient sample size. Do not extrapolate a precise required N.

Separately inspect candidate confirmation sources using provenance, headers and
dates only. Do not score or select a candidate using new target values. Record
availability at decision, source vintage, overlap with old project support,
actual event counts, raw intraday-history availability and target-window parity.
Published announcement-window outcomes cannot be used as pre-decision surprise
features or silently substituted for the current post-decision20/30minute task.
