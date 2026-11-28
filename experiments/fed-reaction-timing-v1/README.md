# Initial reaction and later return: descriptive timing diagnostic

Owner Nicole; prepared, no numerical result yet. D06 of the research reset.
Keep the original171/149 documents of `FED-PXTX-ALL-REL5-v2`; metadata-only
eligibility is fixed before numerical analysis. No fitting or forecast selection.

Under the inferred ET bar-start convention, primary reaction rows require a
release exactly on the five-minute grid and existing market-5min and market
bars entirely in the same XNYS session. Exclude off-grid, missing-support,
session-open/overnight and early-close violations with explicit counts.
Reaction is10000log(Close[market]/Close[market-5min]); the market bar ends at
decision=market+5min. This measures a five-minute response, not an instantaneous
announcement surprise. The original20/30minute returns start at that decision
Close and must match old saved validation targets event by event within1e-11bp.

Run metadata audit first and freeze its SHA256. Later OHLC is not converted to
numbers beyond the previously verified validation-target bound. Construct no
test labels. Report all eligible rows and every event type with document,
instant and date counts, mean/median absolute initial reaction, subsequent
absolute return and signed reaction/future correlation. One instant has total
weight1. Correlations are descriptive; the shared decision Close can induce
mechanical or measurement effects. They establish neither causality nor trading
or forecast value. No selection of large realized moves or favorable subgroups.
Save excluded metadata, audit, private outcomes and aggregate evidence.
