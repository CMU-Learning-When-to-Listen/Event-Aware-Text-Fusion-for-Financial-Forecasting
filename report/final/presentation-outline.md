# Final presentation: working outline

**Superseded for the five-minute video:** use the [December2 whole-project discussion brief](meeting-brief/README.md). These older slides/outline are retained as historical source and are not the current recording plan.

Working outline for a 9-slide talk. The repository does not establish the course's slide count or speaking time; adjust to the confirmed format. The main hypothesis remains **unestablished**. Every numerical result below is development evidence, not independent confirmation. Generate slide numbers from the linked saved results, and keep comparisons from different cohorts separate.

## 1. Research question and answer so far

**Takeaway:** We asked whether release-available Federal Reserve text improves short-horizon signed SPX return forecasts beyond price history and known event metadata. The evidence so far does not establish an incremental advantage.

**Visual/source:** A simple question diagram: price history + event metadata → forecast, with a matched arm adding text. Define the main event endpoint as mean 20- and 30-minute cumulative-return MAE in basis points, weighted so each release instant has total weight one. [Draft question and endpoint](research-reset-draft.md); [evaluation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).

**Speaker notes:** We are testing the value of the specific available text, not whether markets react to monetary policy. Lower MAE is better. A failure to detect an improvement in these experiments does not prove text has no predictive information.

## 2. Why we changed the evaluation

**Takeaway:** The original setup could mix article timing and price support across splits, and a simple baseline exposed a separate modeling weakness.

**Visual/source:** Pair a small leakage timeline with the 140-bar seed-0 comparison: news-model MSE 0.011376 versus last-price persistence 0.010442, on the same 2,236 screened events. The date screen removed 883 suspect articles, and the audited C1 split had no cross-split shared price bars under its stated assumptions. [Baseline and conditions](../../results/screened-price-v1/persistence.md); [split audit](../../docs/MASTER_CHANGE_LEDGER_AND_PIPELINE_AUDIT.md).

**Speaker notes:** This is the earlier price-path task, not the later return experiment. Article publication times remained unverified after the date screen. Persistence is a useful reference, while same-checkpoint article swaps are inference interventions rather than separately trained price-only models. The defect audit does not establish why the original paper obtained its scores.

## 3. A clocked event-return task

**Takeaway:** Define what is knowable at the decision time, then predict subsequent returns with matched histories and targets.

**Visual/source:** Timeline showing a release, decision at release +5 minutes, completed price history, and +20/+30-minute return endpoints from the decision. The strict-calendar audit found 3,583 retained calendar-illegal bars and 172 expected legal bars missing in the older grid. [Clock audit and task](research-reset-draft.md); [clock audit data](../../results/research-reset-audit-v1/clock-audit.json).

**Speaker notes:** We rejected illegal or discontinuous support in the newer cohorts. The five-minute bar-start convention is inferred rather than vendor-confirmed. Decision-close and one-bar-earlier history variants use matched anchors and targets; they are distinct from older price histories. The timing of individual historical text versions is not fully certified.

## 4. Sample and independent evidence

**Takeaway:** Document count overstates the number of independent release dates, and the old reserved period is exposed.

**Visual/source:** 171 training documents / 165 dates; 149 repeatedly used validation documents / 125 dates. Add the holdout audit: 166 of 172 reserved Fed documents use at least one direct close-label bar previously present in C1 test support. [Text coverage](../../results/research-reset-audit-v1/text-coverage.json); [exact-support audit](../../results/research-reset-audit-v1/README.md).

**Speaker notes:** Events sharing a release instant are weighted together; date-block intervals address some temporal dependence. These counts do not certify the complete history of project exposure. We treat reused validation and the exposed reserved Fed period as development, not a fresh final test.

## 5. Does the price reference actually learn?

**Takeaway:** More fitting lowered training error, but did not improve selection performance along the completed schedule; price gains over simple references were small.

**Visual/source:** Use the training/selection curves and the matched price table: selected epoch 25 fit/select MAE 12.445185/6.609677 bp; final epoch 60 11.659571/6.676368 bp. Separately, in the exposed development score period, selected aligned-MAE Transformer 10.433961 versus TrainMedian 10.439788 bp. [Full schedule](../../results/calendar-full-schedule-v1/summary.md); [price optimization](../../results/calendar-optimization-colab-v1/analysis.md).

**Speaker notes:** Fit and selection are different market periods, so their absolute levels are not a direct overfitting gap. The score-period comparison is descriptive, with no new paired uncertainty interval. Continued training and the fixed recipe screen do not prove global convergence or a stable price advantage.

## 6. Text representations and framing

**Takeaway:** Input framing materially changes embeddings, but category probes gave mixed results and do not establish a market-forecast benefit.

**Visual/source:** On 171 training documents, compare raw/default category probes: prefix accuracy 77.6% / 81.6%; full-content macro F1 62.99% / 59.95%. The paired runs used the same 579 chunks and model weights. [Matched framing audit](../../results/fed-qwen-framing-train-h200-v2/summary.md); [input policy](../../docs/FED_QWEN_INPUT_POLICY.md).

**Speaker notes:** The corrected policy appends the tokenizer's terminal marker; historical forecast references used the earlier custom framing. The comparison within each row isolates framing, while prefix versus full content also changes coverage. Category prediction is not return forecasting.

## 7. Controlled text and fusion tests

**Takeaway:** The tested text references did not establish an advantage, and the selected joint readers made zero corrections.

**Visual/source:** On the same 149 reused-validation documents, price + metadata MAE was 18.338819 bp, full text 18.457273 bp, and past text change 18.266538 bp. The latter's gain over price + metadata was 0.072281 bp, with exploratory 10-date-block 95% interval [−0.061149, 0.210708]. Show separately that both matched DEC text heads selected update zero on original-training development. [Direct references](../../results/fed-price-text-references-v1/summary.md); [DEC readers](../../results/fed-dec-reader-train-v1/summary.md).

**Speaker notes:** The direct references use the historical input policy and are exploratory on repeatedly used validation. A zero-update reader produces identical text and metadata forecasts by construction; it is not a precise estimate that language contains zero information. Strong regularization, limited dates, temporal shift, and the tested reader settings limit the inference.

## 8. Can explicit policy facts help?

**Takeaway:** Bypassing the embedding for a narrow set of parsed policy facts did not improve the matched later-development forecast.

**Visual/source:** Price queries + metadata and extraction masks: 14.050743 bp; same inputs plus parsed policy fields: 14.063282 bp. Parsed-content gain −0.012540 bp; exploratory 10-date-block 95% interval [−0.029129, 0.002994]. [Parsed-policy comparison](../../results/fed-parsed-policy-return-v1/summary.md).

**Speaker notes:** Only 71 of 171 training documents contained conservatively extractable current facts; missingness was indicated equally in both arms. The tested facts and prior changes are not consensus expectations or monetary-policy surprises. This weakens a narrow embedding-only explanation; it does not rule out other wording, expectations, models, or clocks.

## 9. Conclusion and final framing comparison

**Takeaway:** We have a more disciplined question and diagnostic evidence, but no independently confirmed text gain.

**Visual/source:** Three boxes: **established** — clock/data problems and bounded training diagnostics; **unresolved** — incremental language value and exact historical text availability; **required for a claim** — a frozen candidate and independent, timestamp-audited cohort. The current source-version audit checked 31 current official documents; one capture matched normalized content 608 seconds after release, and no release-time or five-minute version was verified. [Version audit](../../results/fed-text-version-information-v1/summary.md); [confirmation rules](../../docs/CONFIRMATION_EVALUATION_RULES.md).

**Speaker notes:** The matching capture is later than the decision and does not certify release-time bytes. There is no frozen eligible independent cohort or confirmation score. SPY, if used for future data access, is a different instrument from cash SPX and would need a distinct cohort and matched baselines. **Pending placeholder:** insert the predeclared paired 149-document text-encoding comparison only if its freeze, scorer, provenance, and completed results are verified before presentation; otherwise say “pending” and show no score. Its reused-validation outcome would remain exploratory, not independent confirmation.

## Presenter and team notes

Confirm the course presentation format, exact deadline, speaking time, authors and team speaking assignments. The nine-slide structure above is a planning recommendation, not a course requirement. If the team includes R0–R3, Q-Former or MoE results, use only owner-verified artifacts with a matching reference and keep old-split results separate; never insert unfinished scores. Rehearse the final story and generate paper and slide tables from the same saved metrics. [Delivery workflow](../../docs/FINAL_DELIVERY_WORKFLOW.md).
