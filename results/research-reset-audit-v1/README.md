# Research-reset metadata audits

The November28 exact-support extension in [holdout-exposure.json](holdout-exposure.json)
replaces calendar-date coincidence as the strongest available exposure evidence.
The original date-only audit remains preserved in that file; see
`exact_timestamp_support_audit` and `updated_conclusion` for the extension.

The audit selects only `date` from the frozen price CSV, never converts OHLC,
and constructs no returns, targets, forecasts or evaluation scores. It checks
all11,588 existing C1 emitted-window indices and start/end timestamps against
that timeline, then filters the actually scored screened manifest's2,236 test
events. Its63,577-bar support union exactly matches the prior real-input audit.
The old C1 timeline includes all available timestamp rows; the Fed history uses
the original09:30–16:00 regular-bar filter. These clocks are reproduced rather
than silently replaced with the newer strict-calendar price cohort.

All172 reserved Fed documents pass the metadata-only20/30-minute endpoint
support requirements. Of these,166 use at least one direct Close-label bar
already present in prior C1 test support,165 have all three direct label bars
in that support, and154 have all three bars inside prior scored target
windows. A Fed label uses the reaction-bar Close as denominator and the
+20/+30-minute Closes as numerators. No identical old cumulative-return
anchor/target pair was found, because C1 used a different return origin.
This does not remove exposure: the earlier price campaigns scored the same
realized Close observations within their140-bar OHLC targets.

Only four reserved documents (three dates) have no history or required-path
timestamp intersection with these old test windows: `speech_kugler20240207a`,
`speech_bowman20240403a`, `speech_powell20240403a`, and `min_20240320`
(released2024-04-10). The last prior target bar starts2024-04-08 at14:15 ET.
These four are metadata-nonoverlap candidates relative to the audited C1
campaign, **not a certified independent confirmation set**. Other project
campaigns and pretrained-encoder knowledge have not been comprehensively
audited, and four documents cannot substitute for a well-powered frozen
confirmation protocol. The full Fed reserved period must not be described as
a project-wide previously unseen price holdout. No new test scoring is authorized
or performed by this audit.

Reproduce with `scripts/audit_holdout_support_metadata.py --prices "$FROZEN_PRICES"`.
Three focused tests verify date-only parsing with deliberately nonnumeric OHLC,
old-window provenance checks, and the Fed denominator/endpoint/early-close
support rules. Source and input hashes, per-document timestamp counts and
remaining limitations are retained in the JSON.

![Timestamp-only exposure counts; rows overlap and are not a partition.](holdout-exposure.png)
