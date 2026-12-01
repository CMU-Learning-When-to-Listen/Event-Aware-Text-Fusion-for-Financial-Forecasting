# Minimal school-data access probe

This is an access/schema plan, not a downloaded cohort or an approved final test.
Use the existing institutional route first. No new paid subscription or account
is authorized by this file. Keep licensed market data and credentials private.

1. Through the [official CMU WRDS entry](https://guides.library.cmu.edu/46-897),
   inspect current subscriptions and whether TAQ is actually available to the
   logged-in user. Check table/form names, years, latest available date, download
   limits, and web-query versus programming rights. A listed school database is
   not proof that every member has access to every year or product.
2. Inspect schema only. Required concepts are trade date, SIP dissemination time
   and precision/timezone, ticker root/suffix, trade price/size, sale conditions,
   corrections/cancellations and sequence identifiers. Map actual fields to the
   current vendor specification; do not assume example SQL names are universal.
3. If entitled, obtain **one full regular session for SPY on2024-04-09**, designated
   quality-development data, not a future confirmation date. This is after the
   last examined old C1 price support. Confirm coverage, duplicates, conditions,
   early-close/calendar handling and actual left/right bar labels. Inspect only
   enough data to validate the source pipeline; do not choose an asset or recipe
   by forecast performance. QQQ/TLT are optional later coverage checks, not an
   immediate multi-asset search.
4. Aggregate eligible trades into completed five-minute bars, after validating
   the source's sale-condition/correction rules. Keep actual UTC bar-end offsets.
   Require35 observed past bars and complete decision/20/30minute endpoint support;
   never forward-fill missing target bars. Record raw/clean fingerprints and counts.
5. Before a bulk query or model fit, define the new cohort, development range,
   final-confirmation range, text availability rule and independent-event weights.
   A2026-04-21-or-later scenario is conservative relative to the pinned encoder's
   recorded revision date, not a certified training cutoff. Audit all prior project
   exposure. Existing USMPD event dates show only9 unique dates in that scenario,
   so additional independently timed event coverage must be justified.

SPY is an ETF proxy, not the existing SPX cash index. An ETF task must receive its
own versioned cohort and matched price/text baselines; its score cannot be used
as an improvement over the old SPX benchmark. More assets per release provide
additional responses, not independent policy announcements. Premarket macro
events require a separate liquidity/clock audit and cannot inherit a09:35 OPEN
decision while being described as release+5minutes.

CMU's instructions describe school-email Day Pass and off-campus Full VPN. An
individual WRDS programming account has separate authentication/approval. Never
infer SQL permission from a web Day Pass, request a paid plan, or send credentials
to the repository. If authentication is required, only the account holder completes
that step; the agent handles source inspection, extraction and scientific checks.

## December 1 catalog follow-up

[WRDS Intraday Indicators](https://wrds-www.wharton.upenn.edu/pages/grid-items/wrds-intraday-indicators/) advertises precomputed5-,15-,30-minute trade/quote-derived indicators. This may avoid raw tick exports, but public documentation does not verify SPY inclusion, exact history coverage, five-minute OHLC/endpoint fields, interval timestamp semantics, or the institution's entitlement to this derived product. The [authenticated data page](https://wrds-www.wharton.upenn.edu/pages/get-data/intraday-indicators-wrds/) is the next schema/entitlement check, before requesting any observations. Raw TAQ coverage is not evidence of derived-indicator coverage.

WRDS also documents a [specified event-window extraction macro](https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/taq_event_windows/), which may restrict tick retrieval to relevant windows but is not a preaggregated OHLC source. Neither route is a confirmed independent benchmark. Preserve the declared instrument difference (SPY versus cash SPX), source/version evidence, candidate chronology and prior-exposure audit.

The contemporaneous owner PR51 remained an unchanged draft with timestamp-only candidates and an incomplete text audit. A scoped project-Drive metadata check identified no new verified source; some folder queries returned no entries, so this is not an exhaustive absence claim. No reserved outcomes were acquired or scored during this follow-up.
