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


## December 2: cash SPX five-minute source and candidate roster

**Metadata assessment, not a confirmed dataset entitlement or an outcome evaluation.** The World Bank [reproducibility catalog 688](https://reproducibility.worldbank.org/catalog/688) identifies `data/SPX_full_5min.txt` as a FirstRate Data S&P 500 index five-minute OHLC file, with date-time plus open/high/low/close, no header, US Eastern time, and coverage January 2, 2008 through April 17, 2026. It explicitly says the file requires purchase or human approval and is **not included** in the reproducibility package. The [package file preview](https://reproducibility.worldbank.org/catalog/688/related-materials) does not list that restricted file. The paper's file name is evidence of its input, not evidence that the project possesses or may redistribute it.

The vendor's [SPX product page](https://firstratedata.com/i/index/SPX), observed December 2, lists the S&P 500 index with one- and five-minute OHLC and a displayed range January 2, 2008 through October 2, 2026. The vendor's [index dataset card](https://firstratedata.com/ai/datasets/us-indices-intraday) specifies US Eastern timestamp at **bar start**, OHLC and no volume; its [FAQ](https://firstratedata.com/about/FAQ) says five-minute bars can be reproduced from one-minute bars and that some index session-start bars can be absent. These are vendor claims about this product, not proof of the old frozen price file's vendor or bar clock, complete event coverage, delivery latency, or exact equivalence across vendors. The [license](https://firstratedata.com/about/license) describes research-derived outputs with attribution, and restricts raw-data redistribution; institution-level sharing depends on the licensed rights. No purchase, sample download, bulk download, candidate-price query, or outcome calculation was performed. The vendor metadata page itself embeds an illustrative October 1, 2026 price row; it was inadvertently displayed during metadata inspection. That date is not a listed candidate release; no candidate outcome was inspected.

The range endpoints above are advertised coverage, not verified daily observations. Within the fixed list below, 21 candidate releases (11 statements, 10 minutes) fall strictly after June 6, 2025 and no later than the vendor's displayed October 2, 2026 endpoint; 7 (4 statements, 3 minutes) fall strictly after April 20, 2026 within that range. The latter is a conservative encoder-revision-date scenario, **not a certified training cutoff**. The World Bank paper's April 17 endpoint yields 14 listed releases after June 6, 2025. These are date-overlap counts only, not evidence that any required bar, source version, prior-exposure condition, or eligible test outcome exists.

### Candidate release roster (not a frozen cohort)

The following 31 dates and URLs reproduce the previously audited [official metadata](../fed-recent-source-audit-v1/metadata.csv); dates for minutes are the **release** dates, not their meeting dates. The previously stored current pages have verified hashes and dates, but released-by-decision text bytes remain unverified. One 2025-01-08 minutes capture matched current normalized article text at release +10 minutes 8 seconds; it is not five-minute availability proof. Dates outside an eventual product's coverage or without separately adjudicated text and price support must not be silently retained. Confirm prior project and encoder exposure, text-version tier, session boundaries and source permissions before freezing candidates and before accessing outcomes. Do not select dates based on price responses.

| Release date | Type | Official release | Text body |
| --- | --- | --- | --- |
| 2025-01-08 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250108a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20241218.htm) |
| 2025-01-29 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250129a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250129a.htm) |
| 2025-02-19 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250219a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250129.htm) |
| 2025-03-19 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250319a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250319a.htm) |
| 2025-04-09 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250409a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250319.htm) |
| 2025-05-07 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250507a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250507a.htm) |
| 2025-05-28 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250528a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250507.htm) |
| 2025-06-18 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250618a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250618a.htm) |
| 2025-07-09 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250709a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250618.htm) |
| 2025-07-30 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250730a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250730a.htm) |
| 2025-08-20 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250820a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250730.htm) |
| 2025-09-17 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250917a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20250917a.htm) |
| 2025-10-08 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251008a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20250917.htm) |
| 2025-10-29 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251029a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251029a.htm) |
| 2025-11-19 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251119a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20251029.htm) |
| 2025-12-10 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251210a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251210a.htm) |
| 2025-12-30 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20251230a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20251210.htm) |
| 2026-01-28 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260128a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260128a.htm) |
| 2026-02-18 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260218a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260128.htm) |
| 2026-03-18 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260318a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260318a.htm) |
| 2026-04-08 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260408a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260318.htm) |
| 2026-04-29 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260429a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260429a.htm) |
| 2026-05-20 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260520a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260429.htm) |
| 2026-06-17 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260617a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260617a.htm) |
| 2026-07-08 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260708a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260617.htm) |
| 2026-07-29 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260729a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260729a.htm) |
| 2026-08-19 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260819a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260729.htm) |
| 2026-09-16 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260916a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20260916a.htm) |
| 2026-10-07 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261007a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20260916.htm) |
| 2026-10-28 | Statement | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm) | [Body](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm) |
| 2026-11-18 | Minutes | [Release](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261118a.htm) | [Body](https://www.federalreserve.gov/monetarypolicy/fomcminutes20261028.htm) |

A later live check on December 2 of the same [SPX product page](https://firstratedata.com/i/index/SPX) advertised coverage through December 1, 2026 rather than the October 2 endpoint seen above. Under that displayed endpoint all31 listed dates are in the advertised range, including24 after June6,2025 and10 after April20,2026. These remain metadata-only counts; daily completeness, entitlement and actual delivered bytes are unverified. The page states an annual $99.95 fee for updates after an initial free month; that is not a verified initial purchase quote.

## San Francisco Fed event-study data: metadata-only check

The public [U.S. Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) provides an Excel download of event-window changes. Its [instrument table](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf#page=52) identifies `SP500` as the cash S&P 500 market index and `SPFUT` separately as E-mini futures. The [methodology](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf) defines statement and minutes windows as release minus 10 minutes through release plus 20 minutes; equity changes are relative returns in percent. The public description does not establish a sequence of exact-minute cash prices or the 35 completed OHLC bars needed by this model. It excludes speeches.

This is **not an exact match** for returns from the release-plus-five-minute decision to the 20- and 30-minute horizons, which end at release plus 25 and plus 35 minutes. A window ending at release plus 20 cannot recover those endpoints. Nor is a 30-minute event-window futures-rate surprise available at the release-plus-five decision; it includes later market changes. No contemporaneous surprise should be treated as a predecision input.

A [2026 Federal Reserve article](https://www.frbsf.org/research-and-insights/publications/economic-letter/2026/03/fed-communications-and-inflation-expectations/) describes USMPD surprise data through December 2025. The database page says it was updated October 30, 2026, but this metadata does not establish the 2026 date coverage or completeness of the particular cash-index series. Event timestamps are described as based on the Federal Reserve's event information; the available documentation inspected here does not establish five-minute bar-label or quote-selection semantics for our task.

The workbook is publicly linked. The Fed's [site policy](https://www.frbsf.org/site-policies/) generally permits credited reproduction without private-gain distribution, subject to exceptions including third-party copyright. The underlying high-frequency source is LSEG Tick History; the page does not establish an unrestricted right to redistribute underlying ticks or other third-party material. No data rows, outcome values, or charts were inspected for this check. This source lead does not establish a new independent confirmation cohort or justify changing the task or horizon.
