# Full-session quote source quality

The fixed SPY development probe covers January 2, 2025, 09:30–16:00 New York
time. The private ZIP contains 26,336,828 quote updates across 16 exchanges.
All timestamps and symbols match the request; sequence numbers are strictly
increasing and timestamps never decrease, including across streaming chunks.
Although all 17 form variables were selected, the export contains 14 columns;
BIDEX, ASKEX and NASDBBO_IND are absent, as in the five-minute probe. The reason
is not established. Licensed rows and price values remain private.

All records have CTA source C, condition R and a blank cancel field. Nevertheless,
the full multi-exchange stream contains 670,282 nonpositive bids, 671,666
nonpositive asks, 265,579 crossed updates and 406,087 locked updates; these
counts can overlap. A regular condition alone is insufficient to establish a
usable two-sided quote. No malformed or nonfinite numeric quote fields were found.

The predeclared conservative single-exchange Arca (`EX=P`) reference has
4,641,014 updates, with no invalid state under the fixed rule. Its initial
unknown duration is 3,781,376 ns; the remaining 23,399,996,218,624 ns are valid.
At 79 inclusive five-minute boundaries, 78 are valid and the opening boundary
is unknown. Valid-state ages range from 0.172 to 278.276 ms. All 78 satisfy the
predeclared 60-second age check. With 35 past intervals and six future endpoints,
37 of 38 candidate windows have all required endpoints available; the excluded
window depends on the unknown opening endpoint. This counts endpoint availability,
not predictive samples with verified text or certified continuous OHLC bars.

![Arca endpoint and window coverage](figure.png)

Invalid, canceled or nonregular updates replace the previous state immediately
in the implementation; synthetic transition tests exercise that behavior even
though this Arca extract has no invalidating update. Equal-time updates are
processed by sequence before an inclusive boundary is evaluated. All exported
times are multiples of 256 ns, an observed export representation property rather
than proof of exchange clock precision.

This completes a bounded source/replay feasibility check. It does not establish
NBBO reconstruction, original real-time availability, absence of later backfills,
cross-day quality, event-window coverage, or equivalence of ETF SPY to cash SPX.
No model is trained and no forecasting score or independent confirmation is
produced. The next acquisition must declare its instrument, timing assumptions
and role before consuming any new confirmation outcomes.
