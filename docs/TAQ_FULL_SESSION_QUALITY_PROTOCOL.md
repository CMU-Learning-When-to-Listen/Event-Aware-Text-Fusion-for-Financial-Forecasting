# One-session TAQ quote quality protocol

Prepared before requesting the full session or inspecting its quote values.
This is a source and window-construction diagnostic, not independent confirmation
or a training/evaluation result.

Request SPY consolidated quotes for January 2, 2025 only, 09:30:00–16:00:00
America/New_York inclusive, CSV in ZIP, all 17 selectable fields, no email.
Verify the actual returned schema rather than assuming selected fields were
returned. Preserve the compressed private source and its SHA-256; never publish
licensed rows. Stream the CSV in bounded chunks without extracting the full file.

Check date/symbol/time range, sequence and time ordering, field completeness,
exchange/condition/cancel/source counts, and numeric quote validity. Fail on
unexpected schema, dates, symbols or ordering instead of silently repairing.
The conservative development reference is the single NYSE Arca exchange (`EX=P`),
not consolidated NBBO. A valid state requires CTA source C, regular condition R,
blank cancel flag, finite positive bid/ask and sizes, and bid <= ask. Every Arca
update replaces the previous state: a canceled/nonregular/invalid quote must
invalidate it immediately. State is unknown before the first update. Equal-time
updates follow their sequence. Never discard invalid updates before replay.

Measure time in valid, invalid and unknown states and age at fixed five-minute
boundaries. Use half-open [start,end) five-minute intervals; process observations
through each boundary in timestamp/sequence order. Report 78 intervals, boundary
availability, and the number of intraday windows with 35 past intervals and six
future endpoints. Require valid known states at each required endpoint and report
sensitivity to a predeclared 60-second maximum quote age. No overnight carry.
These endpoint counts do not establish continuous valid OHLC bars: report invalid
duration separately. No predictive score, candidate selection, market advantage
or claim about event-period coverage is authorized by this probe.

One session cannot resolve historical corrections/backfills, original receipt
latency, cross-day consistency, price-source equivalence to cash SPX, or text
version certification. Export timestamp quantization is an observed representation
property, not proof of exchange-clock precision. A usable result enables a later
explicitly scoped source acquisition; it does not replace the project's main
return-MAE question.
