# Audit price-backbone parity before joint Fed training

Owner Nicole; audit completed. No backbone/head training or market-test construction.
Question: can the original171/149 frozen-text candidate documents use exactly
the audited dense-price EMB preprocessing and temporal encoding, and which
historical inputs change under strict calendar filtering?

Use the frozen original alignment by its SHA256, existing text-cache membership,
and the original legacy endpoint implementation for a reference. Numeric prices
are bounded at the final permitted validation target. The strict-calendar loader
and make_clock_cohort are reused directly, with EMB35 bars, six future positions,
10000log normalization and actual UTC bar-end PE. Full42bar union support must
stay inside train/validation and contain no missing expected calendar bars.

`FED-PX6TX-ALL-CAL-REL5-EMB-v1` is a new cohort. Report every strict-calendar
exclusion and changed history; do not silently call the inputs identical.
Preserved20/30minute targets must match the legacy endpoints within1e-11bp.
Text cutoff and last observed-bar availability are checked per release. Multiple
documents at one instant retain their identities; they do not create independent
price observations. Train/validation support intersections must be zero.

Save private history, PE, six labels, timestamps and IDs for later fixed-input
extraction. Publish only aggregate audit/versions/hashes. Passing parity does
not show predictive value, approve independent confirmation, or justify reusing
forecasts from an encoder trained on different histories. The bar-start convention
remains inferred. No new final-test labels are computed.

All171/149 documents retained;26/53 historical windows change;20/30minute labels
match exactly locally, and match the saved old validation cache within7.11e-15bp.
[Result pack](../../results/fed-calendar-price-parity-v1/summary.md).
