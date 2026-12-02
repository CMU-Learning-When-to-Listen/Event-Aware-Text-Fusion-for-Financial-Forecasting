# Forex Factory historical calendar: first audit (data not committed)

Source: Hugging Face `Ehsanrs2/Forex_Factory_Calendar`, `forex_factory_cache.csv` (downloaded 2026-12-01, 68.2 MB, sha256
`f4e92bca4168cfe6e4598d3d2a69ac933dfd6c7c94550e056498a418e3efaf5e`). Third-party scrape of forexfactory.com; licence and
original consensus source not documented. 83,427 rows, 21,514 USD rows, 2007-01-01 to 2025-04-07, about 1,100-1,400 USD
rows per year.

## Findings

- Values agree with widely reported numbers in five spot checks (NFP 2020-02-07: actual 225K, forecast 163K; NFP 2021-01-08:
  -140K vs 60K; NFP 2014-01-10: 74K vs 196K; NFP 2009-03-06: -651K vs -647K; CPI m/m 2022-07-13: 1.3% vs 1.1%). The forecast
  is Forex Factory's consensus, not a Bloomberg/Reuters median; agreement with those was not checked.
- `Forecast` and `Actual` are present for almost every key US event (NFP, unemployment rate, CPI, core CPI, PPI, claims,
  retail sales, advance GDP, core PCE, ISM manufacturing: missing 0%; Federal Funds Rate: 3% forecast missing).
- **Release times are mostly missing and the time zone is the scraper's (Tehran, +03:30/+04:30).** Local time 00:00 is a
  date-only placeholder: 100% of CPI m/m rows, 80% of claims, 73% of NFP. Converting the timestamp to UTC or New York time,
  as a naive loader does, moves these events to 15:30/16:30 ET on the **previous day**. Use the local date, and take release
  times from the official schedules (BLS/BEA 08:30 ET, ISM 10:00 ET, FOMC from the Fed or USMPD), checking exceptions
  (e.g. the 2013 and 2018-19 shutdown delays) against the agency archives.
- Values are first-release as shown on the calendar; whether `Previous` holds revised numbers was not checked.
- `Detail` is a generic description of the indicator, not release text.

## Use

Usable as the consensus for a surprise `actual - forecast` (standardised per event type with training-period standard
deviations), after fixing dates/times as above and a larger cross-check of forecasts against a second source. Text must
come from the official releases (BLS, BEA, Fed archives).
