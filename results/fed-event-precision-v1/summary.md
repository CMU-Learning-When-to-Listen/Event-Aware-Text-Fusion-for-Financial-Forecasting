# Event precision and confirmation-data feasibility

Current data remain useful for development and failure diagnosis. Under the
fixed-reference planning scenarios, they do not justify a strong confirmation
claim about a1% text improvement. This is candidate-dependent evidence, not a
proof that171 documents can never support a useful predictor.

Only training inputs were loaded:171 documents,167 instants and165 dates.
Three purged forward folds yield129 held-forward documents/125 instants/123dates.
The fixed alpha10000 references reproduce every previously published fold score;
there is no new hyperparameter or candidate selection. Public reference aggregates
contain old validation summaries; no raw validation/test input was loaded.

| Forward period | Full-text conditional detectable gain | Text-change conditional detectable gain |
| --- | ---: | ---: |
| 2013-03-20–2016-11-02 | 12.26–14.25% | 2.38–3.48% |
| 2016-12-14–2018-05-23 | 14.40–17.32% | 4.41–4.85% |
| 2018-06-13–2019-05-20 | 6.38–7.84% | 2.21–2.36% |

Pooled secondary ranges are7.33–8.50% for full text and1.94–2.13% for text
change. Under the declared location-shift assumptions, a1% effect has only
about5–6% or26–30% probability, respectively, of a positive two-sided95% lower
endpoint. The targeted80% probability is constructed from the empirical error
quantiles; it is not measured future predictive power. Per-fold results vary.
No precise required future N is extrapolated from these small heterogeneous folds.

![Training-event concentration and conditional detectable gains across historical folds.](precision-and-coverage.png)

Training events comprise87 statements,46 speeches,27 minutes,10 other Board
releases and1 testimony. More overlapping price windows or assets do not create
new independent news events. Event-type/era concentration and changing information
content require an explicit data decision before additional fusion search.

## Candidate confirmation sources

The official [USMPD page](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
and its [methodology](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf) describe
announcement-window asset changes. Statement/minute windows span release−10 to
release+20minutes, whereas this project predicts from release+5 to release+25/+35.
The downloaded workbook supplies no35bar raw history or endpoint decomposition.
Therefore it is not a drop-in final evaluation for the unchanged forecast task.
Its market-based surprise columns include post-release outcomes; they are not
permitted pre-decision expectations.

Metadata-only inspection of the pinned workbook finds280 statement,96 conference,
280 combined-event and207 minutes rows, but487 unique dates across sheets.
After the examined old-price support date, there are42 unique dates, not84
independent events from summing repeated meeting sheets. A conservative post
2026-04-20 revision-date scenario has9 unique dates. This is a metadata scenario,
not an encoder-training-cutoff certificate or proof of data independence.
Asset missingness and contemporaneous text eligibility were deliberately not
inspected; these are maximum date counts. No financial outcome cells were extracted.

Owner [PR51](https://github.com/CMU-Learning-When-to-Listen/Event-Aware-Text-Fusion-for-Financial-Forecasting/pull/51)
still advertises timestamp-only macro counts and an in-progress text audit.
Its1395 training rows(1255OPEN/140REL5) cannot be counted as ready language
supervision. Its early-morning OPEN decisions also differ from release+5 timing.
No owner work was edited or duplicated.

The most actionable next route is the existing school subscription. The
[CMU access guide](https://guides.library.cmu.edu/46-897) describes WRDS school-email
Day Pass and off-campus Full VPN; the school listing includes TAQ. Actual personal
subscription, table/year permissions and query access are not verified. Start with
read-only subscription/schema inspection, then a single complete SPY session.
A SPY/ETF package changes the original cash-SPX instrument and needs a new cohort
and matched comparisons; it must not be presented as the same experiment.
No new account, paid subscription or production data query was initiated.

Decision: keep the current cohort as exploratory development; do not run more
reader/depth sweeps or promote old validation to confirmation. Verify the school
data route and precise source/clock/history coverage before committing to a
larger, versioned prediction task. In parallel finish the already prepared price
optimization when access returns. Final text efficacy/independence remain open.

See [protocol](../../docs/FED_EVENT_PRECISION_PROTOCOL.md), [metrics](metrics.json),
[source audit](source-feasibility.json) and [provenance](provenance.json).
