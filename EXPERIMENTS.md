## December2 completed volatility model comparison and source repair

## December 2: source-restoration experiment completed

The [SEP restoration comparison](results/fed-sep-text-restoration-v1/summary.md) is complete. Its fixed native text run completed200 passes/800 updates, reducing fit MAE27.129→2.320bp but increasing final selection MAE13.652→15.241bp; selection retains pass0. The fixed full refit and142-document frozen score reproduce the prior Local/Metadata/body-only Text exactly (18.118385bp). All original vectors and nonsemantic inputs were independently reconstructed and compared; this is reused development, not independent confirmation. Two new W&B runs and12 artifacts are [cloud verified](docs/updates/2026-12-02-sep-wandb-cloud-verification.md).

The larger [volatility-aware design](results/volatility-semantic-innovation-v1/summary.md) has already completed all training and scoring. Its2.20% descriptive gain over Persistence is unresolved by both date-block intervals; no text or learned interval-score gain is accepted. The [320-document evidence reconciliation](results/fed-text-corpus-scope-v1/evidence-reconciliation.md) preserves original evidence strengths and identifies unresolved scope differences. Ledger remains28 bounded DONE/3 PARTIAL/2 conditional unexecuted. New-period data access and valid semantic counterfactuals remain active work; GPU capacity is available, not the limiting prerequisite.


The [completed package](results/volatility-semantic-innovation-v1/summary.md) reports a2.20% nominal Local price gain with unresolved intervals and zero selected semantic correction. Its learned local interval does not beat the initial local-scale baseline. The follow-up [SEP restoration](experiments/fed-sep-text-restoration-v1/README.md) changes only audited text coverage; no outcome is claimed yet.

## December2 volatility-aware semantic innovation — in progress

The [fixed package](experiments/volatility-semantic-innovation-v1/README.md) compares global/local causal volatility conditioning, then trains a frozen-reference exact-null semantic residual. Two native price jobs are running; event selection, full refit and reused-development evaluation remain pending. No new completed forecasting result is claimed.

## December1 text and content controls — completed development comparisons

The [literal-paragraph reader](results/fed-paragraph-reader-train-v1/summary.md)
completed its matched MLP/attention comparison with selected DEC price features
on114 fit/56 inner-development events; both text heads and both metadata
partners select zero. The [170-document paragraph Ridge comparison](results/fed-qwen-paragraph-comparison-v1/summary.md)
tests a paragraph-pooled 2048-token prefix but not the old single-pass First2048
on that same cohort. D02 remains partial pending the latter comparison.

The [full-refit content controls](results/event-distribution-full-content-controls-v1/summary.md)
evaluate real versus zero semantic inputs on149 exposed development documents
and past-only matched reassignment on142; neither gain is resolved. The
[no-price text-plus-metadata reference](results/fed-text-only-corrected-ridge-v1/summary.md)
scores18.9739bp versus18.3138bp for metadata alone on the same reused149-event
period. Those results are bounded development evidence, not independent
confirmation or evidence that all text is uninformative. The separate three-arm
[paragraph event-token experiment](experiments/event-distribution-paragraph-train-v1/README.md)
is planned; no training results are available.

## December1 frozen event-tail control — completed internal comparison

The [same-architecture frozen-tail control](results/event-distribution-frozen-tail-v1/summary.md)
completed200 passes and800 updates per arm. All paired intervals cross zero on
the reused57-document selection set; the result is not independent confirmation.

## December1 full-price-period event refit — completed development batch

`event-distribution-full-refit-v1` completed two fixed-pass foundations on all
205,201 permitted original-training price windows, four171-document event
refits and a frozen149-document reused-development comparison. Joint
Price/Metadata/Text 20/30-minute MAE is18.295773/20.358044/20.191992bp;
Text-versus-Metadata gain+0.166052bp has5/10-date intervals crossing zero.
Neither price foundation has a resolved gain over Persistence or the training
medians. No independent confirmation or incremental text benefit is established.
[Results, curves and provenance](results/event-distribution-full-refit-v1/summary.md).

The [stored Fed corpus scope audit](results/fed-text-corpus-scope-v1/summary.md)
checks all320 stored documents and existing evidence without market outcomes;
D01 remains partial because original bytes and actual first availability are not
fully certified.

## December1 integrated event-token forecasting — completed development batch

`event-distribution-fusion-v1` completed paired joint/detached quantile foundations
and semantic-zero Metadata/real Text tail adaptations with dense replay. All
four selected durations were transferred as full171-event passes; all weights
and preprocessing froze before one149-event development comparison. Primary
joint Text MAE19.6428bp exceeds Metadata19.3843 and Price18.4931. The text-content
gain interval spans zero at both declared date-block lengths. This is a negative
package result on reused development, not independent confirmation.
[Results, curves and fingerprints](results/event-distribution-fusion-v1/summary.md).

`fed-qwen-truncation-train-v1` completes a separate original-training-only
corrected Prefix2048/Full/PriceMetadata Ridge comparison. Full is modestly lower
than Prefix at the selected alpha but both trail PriceMetadata, with inconsistent
fold direction; coverage and chunking/pooling change together.
[Bounded comparison](results/fed-qwen-truncation-train-v1/summary.md).

## November30 fixed-input price optimization - completed

Seven predeclared recipes share the same native fit/select cache and newly trained reference. The selected MAE recipe scored10.433961bp on exposed development versus10.435478 for the fresh reference and10.439788 for TrainMedian. Differences are small, with no paired interval or independent confirmation. Finite logs and checkpoints were verified; unequal update counts and continued training movement preclude a general convergence claim. [Results, curves and provenance](results/calendar-optimization-colab-v1/summary.md).

## November 27 controlled Transformer depth comparison — completed

Nicole completed depths4/8/12 with identical width, data, six-target loss, full batch204,694, 1,000 updates and optimizer recipe. Depths8/12 shared one H200; the canceled sequential attempt is excluded. Selected validation MAE11.689790/11.692259/11.687593 bp gives no clear depth benefit: all paired primary mean-MAE intervals span zero. Deeper fits lower training loss but worsen late validation. [Result and provenance](results/transformer-depth-sweep-v2/summary.md).

## November 27 shared-query Transformer — completed

Nicole completed `none+Transformer128x4~none~none` on `SPX-PX6-GRID5-v1`: 204,694 training / 40,548 validation windows, six supervised positions through 30 minutes, batch 204,694, 1,000 optimizer updates, one H200, exit 0 in 31m32s including calibration. Selected update 50 mean MAE is 11.689790 bp versus Persistence 11.706526 bp; training continued fitting while late validation deteriorated. This is a small exploratory validation gain. [Result and provenance](results/shared-token-transformer-v1/summary.md).

# Experiment register and reporting rule

This is the protocol and citation index for team experiments. Use the
[research registry](research_home/records.json) for current statuses,
findings and evidence links. The registry feeds the research home. Keep
planned runs, queued runs, completed runs, and measured findings distinct.
Large data, predictions, and checkpoints stay on Delta; link their shared paths
and commit only small run records or summaries here.

## Before a run

Record the question the run answers, the comparison run, the one intended
change, and what stays fixed: manifest and timing policy, event population,
price and article snapshot hashes, code version, model/backbones, training
budget, seed, metrics, and evaluation controls. Publish changed data as a new
version, preserving the prior copy and its audit. Save the exact launch command and a fresh output path.
Run the same evaluation population and metric definitions for both sides.

One-change comparisons support claims about that change. A bundled redesign is
also useful, but label it as a package comparison and do not credit its gain to
one component. A data screen is a validity decision; do not present an
unscreened run with suspect article dates as a clean benchmark merely to make
an ablation. If the population changes, state that the scores are not paired.

## After a run

Add a result note or update the linked handoff with: status, owner, code commit,
manifest, price, and article snapshot hashes, training seed and resolved settings, job ID, exact
command, checkpoint, output path, paired evaluation IDs, metrics with counts and
uncertainty, observed finding, interpretation, limitations, and next action.
Use `PENDING` for unknown fields. A queued job has no result. A smoke run checks
execution, not model quality. Do not copy a result from one checkpoint or data
population into another run's row.

## November 26 training diagnostics and rolling-price comparison

Nicole completed a [CPU training diagnostic](results/fed-training-diagnostics-v1/summary.md): the text-head training loss fell another 10.33% over ten extra updates while validation error rose. This is not an original W&B history or a new selected checkpoint. The loader audit explains 978 as event-window subsampling despite 225,561 available training-period price bars.

At the user's request, a separate [rolling-price training comparison](experiments/dense-price-grid-v1/config.json) replaces event-only training with 204,694 five-minute-grid windows or 68,219 fifteen-minute-grid windows. Both use the same `none+CNN~none~none`, common rolling validation, original target clock and detailed training-loss logging. Real-input separation audit and four focused boundary tests passed. Both fits completed on one H200 in 6m43s allocated time. Selected forecasts have small ordinary rolling-validation gains, but no improvement on the 149 matched Fed validation releases. Continued fitting worsened late validation. [Completed result](results/dense-price-grid-v1/summary.md). No test scoring was performed.

The requested [shared nonlinear decoder](docs/updates/2026-11-26-joint-decoder.md) is implemented and functionally checked, with one or two hidden layers over concatenated price/text representations. This is engineering work, not a completed new text experiment or an early-fusion result. A separately trained price-only readout must be included before assigning any future gain to text.

## Nicole's Fed text pilot (November 24)

[Exact 8B pilot](experiments/fed-spx-text-llama31-8b-v1/README.md), owner Nicole, #55: **training and validation completed November 26**. The 171/149 text arm essentially ties CNN at 20 minutes and is slightly worse at 30; all ALL-cohort matching comparisons are inconclusive. Frozen-price checks passed; one H200, exit 0, 7m46s. [Result pack](results/fed-spx-text-llama31-8b-v1/summary.md). Test remains reserved pending the team freeze.

## Current comparison index

**Fed/SPX price-only checks, completed on validation:** [result pack](results/fed-spx-price-baselines-v1/summary.md).
Last-close persistence beat ridge at 35, 70 and 140 bars. Flagged validation
events are reported separately. Matched compact models and DLinear scores on
this split are pending.

**New planned campaign:** [Controlled improvement v1](docs/experiments/IMPROVEMENT_CAMPAIGN_V1.md)
provides 17 existing-pipeline configurations, a five-arm default smoke screen,
and 11 evidence/implementation-gated designs. Adaeze owns the experiment
design; Nicole is the intended executor. All records remain planned; this
handoff submits no GPU jobs. [Operator prompt](experiments/improvement-v1/NICOLE_PROMPT.md).

The [research decision brief](docs/RESEARCH_DECISION_BRIEF.md) inventories the
current evidence and ranks the next proposed analyses and experiments.

| Run or comparison | Purpose | Intended change | Status and evidence |
|---|---|---|---|
| Screened C1 price baseline | Establish the price-task reference and matched text controls | Uses the November 13 screened C1 manifest | Completed on H200 with full paired controls on 2,236 test events. See [the verified result pack](results/screened-price-v1/summary.md); real and shuffled article MSE are nearly identical for this checkpoint. |
| Screened C1 price replication | Check whether the matched-versus-shuffled result repeats | Training seed 1 under the same screened price protocol | Completed. [Seed-1 pack](results/screened-price-seed1-v1/summary.md). All matched-versus-shuffled intervals include zero. |
| Last-price persistence vs. seed-0 news model | Benchmark the news model against a flat price forecast | Repeat each price channel’s last observed value on the identical 2,236 test events | Completed CPU reanalysis. [Persistence result](results/screened-price-v1/persistence.md) shows 20.81%, 15.85%, and 8.21% lower MSE at 35, 70, and 140 bars. |
| Price controls by pre-event volatility | Test whether the near-zero text gap hides a volatile-regime benefit | CPU reanalysis of the same saved checkpoint and predictions; no model/input changes | Completed: [result pack](results/price-volatility-v1/summary.md). All real-versus-shuffled intervals include zero across three groups, three horizons and four bootstrap block lengths. |
| Screened C1 return redesign | Test Adaeze's return design as a package on the same screened population | Return target, Huber/direction task loss, gate target, and last-value shortcut change together | Merged to `main`. Smoke job `24055019` completed `0:0` (16 events, 3 stages, verified checkpoint/config). Full training job `24055023` (R3) submitted and queued on Delta (`gpuA100x4`, pending with estimated start `2026-11-18 16:36:05`). Paired control jobs `24055030`–`24055031` pending on dependency. No full result yet; see [launch update](docs/updates/2026-11-17-adaeze-r0-r3-launch.md). |
| Return component ablations R0→R3 | Identify which return-design choices matter | Add direction penalty, then full-task gate target, then last-value shortcut, one at a time | Merged to `main`. Full training for R0 (`24055020`), R1 (`24055021`), and R2 (`24055022`) completed `0:0` with verified 1.8 GB checkpoints on 2,302 validation and 2,236 test events. Test return MAEs are 80.92 bp (R0), 81.08 bp (R1), and 81.08 bp (R2); test DHRs are 50.5%–52.9%. Differences between R0, R1, and R2 are minimal ($\Delta\text{MAE} < 0.16\text{ bp}$, R1 vs R2 difference $< 0.003\text{ bp}$). R3 full training (`24055023`) and paired control jobs (`24055024`–`24055031`) are queued on Delta (`gpuA100x4`). See [R0–R2 results handoff](docs/updates/2026-11-18-adaeze-r0-r2-results.md). |
| Independently trained price-only models | Test incremental performance of the news-training package | Start each price-only model from its corresponding price pretraining and compare with the original news checkpoint and persistence | Completed. The news-trained package beat these two references. The last-price rule beat both trained approaches. [Two-seed result](results/screened-price-only-v1/summary.md). |
| Zero return vs. Adaeze R0–R2 | Benchmark return error and direction on the existing test population | Score zero return and always-up forecasts against the same frozen population and eligible directions | Completed descriptive check. Zero-return MAE was 80.49 bp versus 80.92–81.08 bp for R0–R2. [Aligned return summary](results/screened-return-r0-r2-v1/summary.md). |
| Adaeze R3 replay on one H200 | Measure article-match sensitivity of R3 and establish the zero-return reference | Replay Adaeze’s exact code and frozen R3 protocol on Nicole’s personal GPU resource | Completed. Matched and shuffled MAE were almost identical. Zero return had slightly lower error. The H200/A100 comparison is descriptive. [Verified R3 result](results/adaeze-screened-r3-h200-v2/summary.md). |
| Jessica’s Q-Former Stage 3 smoke | Verify that Q-Former weights update after PR #28 | Use Q-Former fusion with the R3 return flags on a small frozen C1 subset | Passed. The projection and LayerNorm weights changed during Stage 3. [Verified smoke evidence](results/jessica-r3-qformer-unfreeze-smoke-v1/summary.md). |
| Simple article readout | Test whether a simple model can use the article content | Add matched or reassigned frozen article features to a price and metadata regression | Completed on 2,191 held-out events. Matched articles did not lower MAE over price and metadata. [Result pack](results/c1-article-readout-v1/summary.md). [Comparison details](docs/RESEARCH_DECISION_BRIEF.md#2-give-the-article-a-simpler-way-to-help). |
| Verified article availability | Test for incremental gains around the first available forecast origin | Audit availability and compare matched text, older text and prices at the verified clock | Proposed. [Comparison details](docs/RESEARCH_DECISION_BRIEF.md#3-check-fresh-news-at-the-moment-it-can-actually-be-read). |

The original unscreened C1 manifest and historical outputs remain preserved for
audit context. The screened subset excludes 883 suspect articles; publication
times for retained articles are still unverified.

## Short-horizon Fed/SPX baseline

**Design proposal, Adaeze Ilodianya:** [short-horizon protocol](docs/experiments/FED_SPX_SHORT_HORIZON_PROPOSAL.md).
Compare the compact price-only architecture and a matched text extension on
20- and 30-minute Close returns from a shared forecast origin. The horizons
are chosen. The [compact price-only validation run](results/fed-spx-endpoints-price-v1/summary.md)
completed with three RTX 4060 seeds. The paired intervals cover zero at both
horizons. The exact text-version audit and its coverage limits are linked in
the result pack. The [Board and testimony audit](results/fed-spx-board-testimony-evidence-v1/README.md)
reviewed 603 events and verified eight testimony PDF bodies by their frozen
cutoffs. The [independent minutes and speech audit](results/fed-spx-minutes-speeches-codex-v1/README.md)
reviewed all 472 assigned events and found no exact-version proof in the
publisher records and archive pilot it checked. The
[combined Fed/SPX news cohort](results/fed-spx-news-cohort-v1/README.md)
reconciles all 1,185 train and validation event IDs and records the sensitivity
to the minutes and speech evidence rules. A [Board release re-check](results/fed-spx-board-recheck-v1/README.md)
adds 10 train and 33 validation rows under the document rule; the cohort file must be rebuilt.
The [macro coverage count](results/macro-coverage-v1/README.md) finds 2,158 candidate training
events before text checks. Decisions and limits are in the
[November 23 update](docs/updates/2026-11-23-fed-spx-text-evidence.md). The matched experiment and held-out
scoring remain pending.

## Frozen-price nonlinear reader pilot — completed November28

Nicole's `fed-joint-reader-pilot-v1` uses the strict171/149 Fed cohort and inherited
frozen depth4 price weights. Five fixed readers use raw20/30minute MAE and a
114-fit/57-dev chronological head split. Each executes250 full-pass updates;
all select update0. MLP-Text fitting MAE drops57.20% while dev worsens; attention
training fluctuates. Final forecasts equal the inherited18.479602bp validation
forecast, so this pilot does not identify language value. Code84733ed; CPU FP32;
no new GPU submission or market-test scoring. All final weights, curves and
predictions stay in private run storage. [Protocol](docs/FED_JOINT_READER_PILOT.md),
[result](results/fed-joint-reader-pilot-v1/summary.md),
[provenance](results/fed-joint-reader-pilot-v1/provenance.json).

## Event precision and source feasibility — completed November28

Nicole's `fed-event-precision-v1` reconstructs fixed alpha10000 Ridge references
on the same3 purged training-era folds, retaining129 held-forward documents and
123dates for conditional precision planning. Pooled detectable relative-gain
scenarios are7.33–8.50% full text and1.94–2.13% change text, not universal power
or sample-size requirements. Source metadata rejects USMPD as a drop-in match for
the current prediction task and identifies a school-data entitlement probe.
No raw validation/test inputs or external asset outcomes are used. Four tests and
an independent16-calculation numerical review pass. [Protocol](docs/FED_EVENT_PRECISION_PROTOCOL.md),
[result](results/fed-event-precision-v1/summary.md),
[source audit](results/fed-event-precision-v1/source-feasibility.json).

## Current official text content and version audit — November29

Nicole's `fed-text-version-information-v1` verifies 31 existing official HTML
snapshot hashes and extracts paragraph/content counts and statement policy fields.
Fixed earliest/latest statement and minutes PDFs supply partial cross-format
checks; archived capture evidence is separately qualified by capture time.
No embeddings, original-model truncation or return outcomes are measured.
[Protocol](docs/FED_TEXT_VERSION_INFORMATION_AUDIT.md),
[result](results/fed-text-version-information-v1/summary.md),
[provenance](results/fed-text-version-information-v1/provenance.json).

The [confirmation rules](docs/CONFIRMATION_EVALUATION_RULES.md) and intentionally
incomplete manifest are preparation, not a new forecasting experiment. The
[full-session quote protocol](docs/TAQ_FULL_SESSION_QUALITY_PROTOCOL.md) extends
source quality checking; no confirmation score has been read.

## Full-session quote quality and fresh optimization preparation — November29

Nicole's `taq-full-session-quality-v1` extends the fixed source probe to one
complete SPY session. Streaming checks cover26,336,828 messages; Arca has78/79
available five-minute boundaries and37/38 complete endpoint windows. Independent
vectorized recomputation agrees. This is source quality, not NBBO, cash-SPX
equivalence, event coverage or a forecasting result.
[Result](results/taq-full-session-quality-v1/summary.md),
[protocol](docs/TAQ_FULL_SESSION_QUALITY_PROTOCOL.md).

`calendar-optimization-fresh-v1` is planned, not trained. It retains the fixed
seven-recipe budget, but uses one immutable fit/select cache and a newly trained
reference in every comparison. Historical fit byte identity remains unresolved;
the old checkpoint is not silently reused. CPU preparation,15 focused checks
and an actual audit-only entry point pass. GPU/runtime preflight is pending.
[Protocol](experiments/calendar-optimization-v1/README.md#fresh-input-successor-cpu-checked-gpu-execution-pending).

## Entry template for future work

## Finish the original dense-price schedule — December 1

`price-loss-influence-v1` completed the bounded B05 diagnostic on one frozen
checkpoint: all144,244 fit readout gradients and1,024 metadata-selected full
gradients. Large moves carry more norm mass under SmoothL1 than MAE; this is
not a net-update or causal training claim. [Result](results/price-loss-influence-v1/summary.md).

`fed-parsed-policy-return-v1` completed the separately frozen direct-content
comparison. Both certified convex heads select10000; later original-training
MAE is14.050743bp for metadata/masks and14.063282bp with parsed fields added.
The tiny negative paired gain is unresolved and does not establish the general
information value of text. All16 solves pass certificates; selection/refit
finished before the separate late target file was made available.
[Result](results/fed-parsed-policy-return-v1/summary.md).

`fed-numeric-content-probe-v1` completed a fixed training-text-only probe of
explicit policy-rate bounds:71 labeled statements,60 fit and11 later training
statements. Raw/default Qwen Ridge probes have0.661/1.078 percentage-point MAE,
versus0.091 for the previous public parsed target. The small, era-confounded
diagnostic is not a return result or proof of absent numeric information.
[Result](results/fed-numeric-content-probe-v1/summary.md).

`fed-dec-reader-train-v1` completed an audited, original-training-only
five-arm comparison on the selected DEC price weights. It rebuilds matched
event inputs and retains the corrected token-chunk cache. It does not reuse
historical EMB hidden states or open original validation/test.
[Result](results/fed-dec-reader-train-v1/summary.md): PriceOnly selects125 updates,
while both text and both metadata heads select0. Strong text fitting does not
improve later-event accuracy. PriceOnly's small improvement remains uncertain.
[Protocol](experiments/fed-dec-reader-train-v1/README.md).

`calendar-full-schedule-v1` completed the verified epoch25 cosine checkpoint
through its originally specified epoch60 schedule. Model, fit/select inputs,
optimizer, shuffle/RNG state and learning-rate trajectory are preserved. This
is a continuation, not a new hyperparameter candidate. One H200 was used
on Nicole's personal GPU resource. No 2018–2019 score or final outcomes are
opened. Fit MAE improved to11.659571bp at60, but selection MAE worsened to
6.676368bp; epoch25 remains the selected minimum. Continued training did not
improve the selected forecast, and convergence is not certified. See the
[result](results/calendar-full-schedule-v1/summary.md) and
[pinned protocol](experiments/calendar-full-schedule-v1/README.md).

Copy this block into a focused result note linked from the index:

```text
Question / hypothesis:
Comparison run and exact one change (or explicitly named package):
Held fixed (manifest/hash, population, code, model, budget, seed, metrics):
Owner and status (planned / queued / running / completed / failed):
Command, code commit, environment, job ID, checkpoint, output path:
Validation selection rule and test evaluation population:
Metrics, eligible counts, paired uncertainty, controls:
Observed finding (include negative or inconclusive results):
Interpretation, limitations, and next action:
```

## Final-delivery assets

Use [results/README.md](results/README.md) for linked metric sources, result-pack
templates and figures; use [report/final](report/final/README.md) for versioned
final writing. The [delivery workflow](docs/FINAL_DELIVERY_WORKFLOW.md) explains
owner handoffs and how these feed the paper and presentation.

## Compact direction-loss ablation

**Completed, validation only:** [Compact direction-loss ablation](results/compact-direction-v1/summary.md). The penalty did not improve MAE or H140 direction accuracy; Smooth L1 remains the default.

## Separate Fed/Treasury cross-attention and gate pilot

**Completed, validation only:** [Fed/Treasury cross-attention × gate pilot](results/compact-treasury-crossattention-v1/summary.md). No change had the lowest MAE; attention worsened the matched pooling comparison with and without the gate. Not an intraday SPX or screened C1 result.

## Post-release move size (realized volatility) — completed, validation only

**Completed, price-only, exploratory:** [Post-release RV forecast](results/fed-spx-post-release-vol-v1/summary.md). On `FED-PX-REL5-v1` (978 train / 207 validation), the 20/30-minute realized volatility after the decision Close is forecastable from pre-release volatility (R² of log RV 0.42–0.46) and not from clock time; event type adds no resolved gain, and a model fit on 150,311 ordinary-day windows predicts as well as or better than one fit on the releases. FOMC statements and minutes show the largest premium over ordinary windows (18 and 17 validation rows). No text arm and no test row used.

## Text-signal synthesis — completed, validation only

**Completed, exploratory, negative:** [Text-signal synthesis](results/text-signal-synthesis-v1/summary.md). Across Fed releases, CAMEF event summaries and official BLS/BEA release text, four readers (frozen embeddings with ridge, residual-exclusive reader, end-to-end LoRA, tuned stance extractor) and volatility, signed-return and daily-yield targets, no pre-specified primary test showed a text gain over its no-text reference. Four ablation cells are listed as leads to re-test, not findings; the planted-signal test shows the Fed null constrains effects far less than the CAMEF null. New in this entry: [macro numerical surprise](results/ffx-macro-surprise-v1/summary.md) (2-year yield M2 gain not confirmed on 2020-2024) and [official-text M3](results/ffx-macro-text-v1/summary.md) (text worse than the numerical surprise). No test row used.

## Daily news-embedding panel (category baseline, novelty, stress gating) — completed, validation only

**Completed, exploratory, null:** [CAMEF daily embedding panel](results/camef-daily-embedding-panel-v1/summary.md). Both pre-specified primaries (pooled multi-target PLS at h = 1; stress-gated novelty for log VIX at h = 5) fail for frozen RoBERTa-large and Qwen2.5-7B; ridge cross-validation shrinks every text arm to zero, and a same-session explanatory control also finds nothing, so this readout cannot see news direction. Includes a literature table (abstract-level) on why published gains appear (cross-section size, category and identity baselines, lookahead). Four of 126 ablations are nominally positive at 0.2-0.7% of MSE: leads, not findings. No test row used.

## LLM direction scores and industry cross-section on CAMEF — completed, validation only

**Completed, exploratory, nominal positives not confirmed:** [Direction scores and cross-section](results/camef-direction-crosssection-v1/summary.md). Qwen2.5-7B letter-probability scores (equity, yields, VIX, surprise) with Ken French 12-industry returns and FRED yields. On 2017-10 to 2019-12 the same-session test (PC) passes for the base labeler (+3.1%) but not for Instruct masked (+1.2%), and the next-session and industry primaries (F1, CS1) pass; on the 2020 window the same-session test fails for both labelers. The next-session gain is mostly the reaction of weekend/holiday-dated events (horizon profile is zero at placebo horizons), and date/number masking does not change the labels, but no point-in-time model was available. Leads, not findings. No test row used.

## Direction fine-tuning (residual-exclusive end-to-end reader) — completed, validation only

**Completed, exploratory, formal pass for P1 with unresolved confounds:** [CAMEF direction fine-tuning](results/camef-direction-ft-v1/summary.md). RoBERTa-large (10 seeds) gives a small same-session gain over the no-text baseline (+0.82%, interval above zero) and over the pair-broken control, concentrated in 2017-2019 (2020 point estimate +0.10%, interval includes zero); the next-session aggregate gain is larger (+4.2%, driven by log VIX and market). Qwen2.5-7B LoRA never left epoch 0 (P2 uninformative). Event summaries contain dates and numbers and the control is effectively a no-training arm, so the gain is not attributed to news direction. No test row used.

## Direction fine-tuning confirmation (masked text, matched controls) — completed, validation only

**Completed, exploratory, both primaries pass (P3 marginal), confounds remain:** [Masked-text confirmation](results/camef-direction-ft-confirm-v1/summary.md). With dates and numbers removed, RoBERTa-large keeps +0.49% (same session) and +2.49% (next session) of baseline MSE over 5 seeds; trained pair-broken controls (masked and unmasked) are at zero. Masking removes about 40% of the unmasked gain. Topic-word regime information, event-date alignment and lookahead are not excluded; the effect is mostly in 2017-2019. A lead for an independent-window test, not a finding. No test row used.

`fed-qwen-development-framing-v1` has a reviewed [staged downstream Ridge
protocol](experiments/qwen-framing-frozen-ridge-v1/README.md) and passing
synthetic ordering and parity tests. It fixes common price/metadata features and
compares raw/default Full and Delta text arms using training-only selection,
then requires frozen heads before one score on the previously exposed validation
events. Actual downstream preparation, fitting, replay and scoring are pending;
this preparation is not an independent test or a predictive finding.

## Integrated distribution-aware event-token model

`event-distribution-fusion-v1` is a new, finite [2x2 package](experiments/event-distribution-fusion-v1/README.md): auxiliary risk gradients to the price state versus detached width calibration, crossed with metadata-matched semantic-zero versus real text. It uses an immutable dense foundation, copied two-block early-fusion tail and dense replay. CPU mechanism/provenance tests pass; real CUDA smoke and training remain pending. Primary signed-return MAE and the33-task evaluation framework are retained; no predicted success is claimed.


### December2 conditional external-period closeout

[fed-spx-conditional-forward-2026-v1](results/fed-spx-conditional-forward-2026-v1/summary.md), owner Nicole: fixed eight2026 release dates, no-fit/no-purchase comparison, committed source`c0386ac931a93273c0e155c6c6566e64d9c974f9`, H200 exit0. Text predictions frozen before new market values, all forecasts before targets. Primary Text/Metadata are exactly equal through verified zero readouts. Local price does not beat Persistence; no-price text-plus-metadata secondary point gain remains unresolved. Source assumptions andN8prevent strict independent confirmation. [Protocol](experiments/fed-spx-conditional-forward-2026-v1/README.md), [metrics](results/fed-spx-conditional-forward-2026-v1/metrics.json), [provenance](results/fed-spx-conditional-forward-2026-v1/provenance.json). No model selected after this score.

[fed-joint-policy-sensitivity-v1](results/fed-joint-policy-sensitivity-v1/summary.md) independently recomputed two coherent fit-only joint action/rate edits versus wording controls; TextNative response0.002286bp versus0.001891bp control, not an accuracy result. [Final corpus reconciliation](results/fed-text-corpus-scope-v1/final-scope-review.md) completes boundedD01 audit with explicit source/availability unknowns.

## Text-forecasting report (paper-style summary of the text-signal programme) — completed, validation only

**Report:** [Text-forecasting report](results/text-forecasting-report-v1/report.md) with eight figures: extractor F1, forest plot of all CAMEF primaries, horizon profile, hold-out traces, arms by window, per-seed gains, gain by year and by target; links the team's merged price-and-text results. No new test; no test row used.
