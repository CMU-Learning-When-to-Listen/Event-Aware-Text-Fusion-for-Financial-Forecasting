# Naming: cohorts, architectures, comparisons and controls

Adopted November 23, 2026 (Adaeze). **Refer to every model, data set and gate by its ID.**
Do not write "the model", "this run's model", "the data" or "the gate" in code comments, result
notes, PRs, chat handoffs or agent answers. A sentence such as "the model beat persistence" must
name the architecture ID, the training cohort and the scoring cohort.

New IDs are added to the tables here in the same PR that first uses them. Never change what an
existing ID means; create a new version instead.

## November 29 CPU reference packages

These IDs describe development comparisons, not new certified market benchmarks.

| ID | Definition |
|---|---|
| `SPX-PX6-CAL-GRID5-DEC-MS20S-v1` | DEC six-target windows with complete current-plus19-prior-XNYS-session support, purged at all fit/select/score boundaries; used by `calendar-multiscale-reference-v1`. |
| `SPX-PX6-CAL-GRID5-DEC-CTX512-v1` | Existing DEC score anchors restricted to512 consecutive legal observed Close bars plus six same-session targets, entirely within each exposed score period; used by `pretrained-price-reference-v1`. |
| `none+ChronosBoltTiny(frozen)~none~none` | One pinned pretrained Close-only quantile forecaster; report35/512 context explicitly, fixed0.5 quantile and six cumulative-return conversion. Its weights postdate the historical development eras; training contamination is unresolved. |

Short167 and Multiscale in the multiscale result pack are two feature packages
of `none+Ridge~none~none`, with separately fit scalers and inner-select alpha.
They share the MS20S cohort. The pretrained comparison's Ridge and TrainMedian
reuse earlier fixed fits, restricted to exactly CTX512 anchors; the pretrained
forecaster has no project-specific fitting cohort. Input information and training
history differ, so a score contrast cannot isolate a pretraining effect. The
earlier planned `none+Chronos2(frozen)~none~none` is a different architecture and
was not executed in this batch.

## 1. Cohort IDs (which releases)

Format: `<SOURCE>-<CONTENT>[-<EVIDENCE>]-<CLOCK>-v<N>`

| Part | Values |
|---|---|
| `SOURCE` | `FED` Federal Reserve releases (catalog v2). `MACRO` U.S. statistical releases (planned). |
| `CONTENT` | `PX` complete price input and 20/30-minute targets. `PXTX` the same plus exact release text proven public by the text cutoff. |
| `EVIDENCE` (only with `PXTX`) | `ALL` every audited eligible class. `STRICT` official record or archive copy before the cutoff only. |
| `CLOCK` | `REL5` decision time = release + 5 min rounded up to the 5-minute grid, text cutoff 5 min before it. `OPEN` pre-market release, decision time 09:35, text cutoff 09:30. `REL5+OPEN` the union. |

| Cohort ID | Train / Val / Test rows | Defined by |
|---|---:|---|
| `FED-PX-REL5-v1` | 978 / 207 / 216 | `data/fed_spx_endpoints.py` (train/val), `scripts/build_fed_spx_test_population.py` (test) |
| `FED-PXTX-ALL-REL5-v1` | 160 / 123 / 121 | `results/fed-spx-news-cohort-v1/eligible_cohort.csv`, `results/fed-spx-test-text-v1/test_text_ledger.csv` |
| `FED-PXTX-STRICT-REL5-v1` | 90 / 27 / 26 | the rows above whose evidence class is official-record or pre-cutoff archive copy |
| `FED-PX-OPEN-v1` | 153 / 37 / 43 | `scripts/build_fed_spx_premarket_population.py` |
| `FED-PXTX-ALL-OPEN-v1` | pending | pre-market text checks (running November 23) |

A **row** is one release with its price window. Releases at the same minute share a **release
instant**. Instants are a weighting unit (each instant has total weight 1), not a cohort.

## 2. Architecture IDs (what the forecaster is)

Format: `<TextEncoder>+<PriceEncoder>~<Reader>~<Fusion>`

| Part | Meaning | Values used so far |
|---|---|---|
| `TextEncoder` | Turns release text into vectors. Add `(frozen)` when not trained. | `none`, `Llama-<size>(frozen)`, `<name>(frozen)` for a small encoder |
| `PriceEncoder` | Turns the 35 OHLC bars into vectors | `CNN` (`model/compact_return.py`), `MOMENT` |
| `Reader` | How text vectors become the few vectors fused with price | `none`, `Pool` (average), `CrossAttn` (price and text attend to each other), `QFormer` (a fixed set of learned queries read the text) |
| `Fusion` | How text changes the price forecast | `none`, `Add` (price + text correction), `Gate-Learned` (price + g × text, g learned from forecast error), `Gate-Granger` (g also supervised by the Granger target), `Gate-Const<g>` (fixed g), `MoEGate` (router over experts) |

Each ID names **one** design. Alternatives are separate IDs, never written with `|`.

| Architecture ID | Where | Notes |
|---|---|---|
| `none+CNN~none~none` | `fed-spx-endpoints-price-v1`, `fed-spx-matched-control-v1` | Price-only baseline. Three seeds, frozen. |
| `none+DLinear~none~none`, `none+Ridge~none~none`, `Persistence` | `fed-spx-matched-control-v1` | Baselines. `Persistence` forecasts a zero return from the decision-time Close. |
| `Llama-<size>(frozen)+MOMENT(frozen)~CrossAttn~Gate-Granger` | `model/gs_fuse.py` default | Original GS-Fuse. Also has `~QFormer~…` and `~…~MoEGate` variants (`model/variants.py`). |
| `<TextEncoder>(frozen)+CNN(frozen)~Pool~Add` | planned Fed/SPX text arm | Proposed by Adaeze for the text-model owner. Not yet built. |
| `<TextEncoder>(frozen)+CNN(frozen)~Pool~Gate-Learned` | planned | Trust-aware arm. |

## 3. Comparison labels

Every reported number states: `<ArchitectureID> @ train:<CohortID> → score:<CohortID>[ <split>]`

Example: `none+CNN~none~none @ train:FED-PX-REL5-v1 → score:FED-PXTX-ALL-REL5-v1 val`.

Run IDs (such as `fed-spx-matched-control-v1`) name a registered execution and its evidence. They
are not model names.

## 4. Baselines versus controls

- **Baseline:** an independent reference forecast with its own architecture ID (`Persistence`,
  `none+Ridge~none~none`, `none+DLinear~none~none`, `none+CNN~none~none`).
- **Control:** the *same trained* text architecture with one input or component neutralized, scored
  on the same rows. Write it as a suffix on the architecture ID:
  - `[text=zero]` text vector replaced by zeros.
  - `[text=shuffled-<seed>]` text from another same-split release that was public by this
    release's cutoff (frozen donor draws).
  - `[gate=0]` or `[gate=<g>]` gate fixed at inference.
- A control isolates what the text or gate contributes. A baseline shows whether the whole design
  beats simpler forecasts. Report both, and never call a baseline a control.

`fed-spx-matched-control-v1` predates this rule. Its CNN is the baseline `none+CNN~none~none`;
the text arm will reuse it as its frozen price encoder.

## November 24 Person 4 exact IDs

`FED-PXTX-ALL-REL5-v2`: 173 / 149 / 172 releases, defined by the merged v2 ledgers and verified-text manifest. The #55 training configuration drops the two documented truncated train texts (171 used); validation is unchanged. Preserve that exclusion in every comparison label/provenance record.

`Llama-3.1-8B(frozen)+CNN(frozen)~Pool~Add`: Nicole's exact #55 architecture, implemented in `scripts/run_fed_spx_text.py`, using the frozen `none+CNN~none~none` checkpoints. Training and validation completed November 26; see `results/fed-spx-text-llama31-8b-v1/summary.md`. Test remains reserved. The registered pilot records token budget, preprocessing and evaluation controls.

## November 26 rolling-price cohorts

`SPX` denotes the existing cash-index OHLC file, without an event/text filter.
`GRID5` and `GRID15` select hypothetical release anchors every 5 or 15 minutes,
aligned to 09:30 ET. The decision time is five minutes after that anchor,
preserving the original 35-bar information cutoff and 20/30-minute labels.
No component-stock panel is implied.

- `SPX-PX-GRID5-v1`: 204,694 training windows and 40,548 validation windows,
  constructed by `data/dense_price_endpoints.py`. Full price support stays
  within each temporal partition. No test cohort is constructed.
- `SPX-PX-GRID15-v1`: 68,219 training windows, the 15-minute subset of GRID5
  training anchors. The initial training comparison selects and scores on
  the common `SPX-PX-GRID5-v1 val`, not a separate GRID15 validation score.

The architecture remains `none+CNN~none~none`. Dense-training RMS scaling and
the training population differ from the earlier Fed-event-only experiment;
report this as a training-population package comparison. Validation selection
uses the common rolling-price grid; `FED-PX-REL5-v1 val` and
`FED-PXTX-ALL-REL5-v2 val` are scored after checkpoint selection.

## November 26 shared nonlinear decoder implementation

- `Llama-3.1-8B(frozen)+CNN(frozen)~Pool~MLP1-Residual`: pooled text is
  projected to 32 dimensions, concatenated with the 64-dimensional frozen
  price context, and passed through a joint MLP with one 32-unit GELU hidden
  layer and a two-output correction. The correction is added to the frozen
  price forecast. Implemented, not benchmarked.
- `Llama-3.1-8B(frozen)+CNN(frozen)~Pool~MLP2-Residual`: the same design with
  two 32-unit GELU hidden layers in the joint decoder. Implemented, not benchmarked.

Both are opt-in `CompactReturn(fusion="joint_mlp")` variants. The text head
receives price context before its nonlinear layers, allowing price-dependent
text corrections. This is encoded-feature fusion; no token-level early-fusion
result is claimed. The existing `~Pool~Add` design remains the default and is
the architecture of the completed exact 8B result. See the
[implementation and comparison requirements](updates/2026-11-26-joint-decoder.md).

## November 27 shared-query price Transformer

- `SPX-PX6-GRID5-v1`: the same 204,694 train / 40,548 validation rolling
  windows as `SPX-PX-GRID5-v1`, with six supervised cumulative returns at
  +5/+10/+15/+20/+25/+30 minutes. A new ID distinguishes the changed target
  task. There is no constituent-stock panel and no test cohort is constructed.
- `none+Transformer128x4~none~none`: linear OHLC embedding, four pre-LN
  Transformer layers (width 128, four heads, FFN 512), one shared learnable
  prediction vector expanded over six temporally encoded future positions,
  and one shared linear output projection. The run is
  `shared-token-transformer-v1`; [protocol](../experiments/shared-token-transformer-v1/README.md).

The depth comparison adds `none+Transformer128x8~none~none` and
`none+Transformer128x12~none~none`, with the same width, query/readout, cohort,
six targets, full batch and update budget. `transformer-depth-sweep-v1` reuses
the completed depth-4 fit and runs depths 8/12 sequentially on one H200.
[Fixed comparison](../experiments/transformer-depth-sweep-v1/README.md).

`transformer-depth-sweep-v2` supersedes the canceled sequential attempt: depths8/12 run concurrently as two processes sharing one H200, with all scientific settings retained. [Concurrent protocol](../experiments/transformer-depth-sweep-v2/README.md).

## November 27 research reset — planned references and candidates

These names reserve distinct candidates for [NEXT_PHASE_PLAN](NEXT_PHASE_PLAN.md).
They are not implemented/runnable/completed experiments; exact configs and any new cohort IDs must
be frozen before submission. Existing IDs and data versions retain their meanings.

| Planned ID | Intended definition |
|---|---|
| `TrainMedian` | Per-horizon constant median fitted only on the corresponding training fold. |
| `CalendarMedian` | Train-fitted conditional median by a predeclared calendar/time-of-day partition, with train-only fallback. |
| `EventMetadata` | Low-capacity predictor using only known release category and calendar metadata; exact estimator fixed before fit. |
| `none+GBDT~none~none` | Gradient-boosted tree reference on a predeclared set of past-only price/calendar features. |
| `none+Chronos2(frozen)~none~none` | One pinned inference-only pretrained forecasting reference; input history and any covariates recorded explicitly. |
| `TFIDF+none~Pool~Ridge` | Train-fitted sparse document representation and regularized linear text-only endpoint predictor; no price encoder. |
| `Qwen3-Embedding-0.6B(frozen)+none~Pool~MLP` | Text-only reference with the official embedding interface and a small trained endpoint head. |
| `Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~Pool~MLP1-Residual` | Joint MLP over fixed price context and paragraph-aggregated text; same price checkpoint as its paired reference. |
| `Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~CrossAttn~QueryResidual` | Six price-conditioned future tokens query projected paragraph embeddings through a small cross-attention residual adapter. |

Top-block adaptation, longer/multiscale histories, changed information cutoffs and distributional
targets require separately specified variants/cohorts; none is silently included in the definitions above.

## November 28 strict-calendar information-clock cohorts

- `SPX-PX6-CAL-GRID5-DEC-v1`: calendar-legal complete five-minute bars,35 observed bars
  ending at the decision-time Close, six subsequent cumulative return targets.
- `SPX-PX6-CAL-GRID5-EMB-v1`: identical anchors, targets and conservative union-support
  split masks, but history ends one observed bar earlier (before the decision's anchor bar).
  Real overnight/DST offsets are preserved; no assumption of a five-minute overnight gap.

Both are built by `data/decision_price_endpoints.py`; they exclude incomplete/session-external
bars under the inherited inferred bar-start convention and reject windows crossing missing
expected calendar bars/sessions. Full permitted train/validation populations are205201/40717
for both clocks, with zero shared price bars. They are distinct from older GRID5 cohorts.

`calendar-clock-pair-v1` uses only earlier training-era folds of those cohorts:
fit144244 (before2016), select36032 (2016–17), score24855 (2018 through2019-05-22).
All full-support intersections are zero. These are development partitions, not a new independent
test. The unchanged architecture is `none+Transformer128x4~none~none`.

## November 28 fixed text-information references

- `Qwen3-Embedding-0.6B(frozen)+none~First2048~Ridge`: first2048 Qwen-token
  frozen document embedding, fold-local scaling and regularized linear readout.
- `Qwen3-Embedding-0.6B(frozen)+none~TokenWeightedPool~Ridge`: full-document
  chunk-token-weighted normalized mean, the same fold-local scaling/readout.

`fed-text-information-v1` compares these with `TFIDF+none~Pool~Ridge`,
`EventMetadata` and `TrainMedian` on the existing171/149 subset of
`FED-PXTX-ALL-REL5-v2`, at20/30minutes, with train-only chronological selection.
`EventMetadata` is Ridge on category/weekday indicators and release-time sine/cosine.
This is an exploratory reference comparison; order is lost by full-document pooling.

## November 28 separate conditional-risk references

- `TrainQuantiles`: fit-only unconditional signed-return quantiles .1/.5/.9,
  separately for each of the six cumulative-return horizons.
- `PastRMSQuantiles`: past35bar five-minute-pair return RMS scale, with fit-only
  floor and per-horizon standardized-return empirical quantile calibration.

`calendar-risk-quantiles-v1` compares these with a fixed quantile-objective
`none+GBDT~none~none` on the existing167 past-only features. Pinball/interval
scores answer a separate distributional question; they do not replace signed MAE.

## Strict-calendar Fed price/text parity candidate

`FED-PX6TX-ALL-CAL-REL5-EMB-v1` keeps the original Qwen171/149 document
membership as the candidate population, with35 strict-calendar EMB price bars
and six+5..30minute targets. `fed-calendar-price-parity-v1` audits retention,
original20/30minute label parity, actual UTC PE, changed historical inputs and
full support separation. Final retained counts are the audit output, not assumed.
It is a distinct price-input/target cohort from `FED-PXTX-ALL-REL5-v2`.

`fed-price-text-references-v1` fixes these direct-event CPU references:
`EventMetadata-Availability` adds token length/prior-document availability/gap
to the category/calendar baseline; `none+PriceFeatures~none~Ridge` adds twelve
past-only price summaries. Full text uses
`Qwen3-Embedding-0.6B(frozen)+PriceFeatures~TokenWeightedPool~Ridge`; strictly past
statement/minute differences use
`Qwen3-Embedding-0.6B(frozen)+PriceFeatures~PastChangePool~Ridge`.
All keep the same metadata controls and train-only preprocessing. They are linear
event-trained references, not replacements for dense Transformer pretraining.

## Frozen-price nonlinear reader pilot

`fed-joint-reader-pilot-v1` uses `FED-PX6TX-ALL-CAL-REL5-EMB-v1` with frozen
`none+Transformer128x4~none~none` price weights. New architecture IDs:
`none+Transformer128x4(frozen)~none~PriceResidualMLP32` (PriceOnly),
`EventMetadata+Transformer128x4(frozen)~JointResidualMLP32~none` (MLP-Metadata),
`Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~JointResidualMLP32~none`
(MLP-Text), `EventMetadata+Transformer128x4(frozen)~PriceQueryCrossAttention128~ResidualMLP32`
(Attn-Metadata), and
`Qwen3-Embedding-0.6B(frozen)+Transformer128x4(frozen)~PriceQueryCrossAttention128~ResidualMLP32`
(Attn-Text). Metadata partners retain the same nominal module shapes with zero
language channels. `[language=removed]` and `[language=past-same-kind]` denote
inference interventions on the same fitted text head. See the
[frozen pilot protocol](FED_JOINT_READER_PILOT.md).

## Distribution-aware event-token experiment

`event-distribution-fusion-v1` retains the dense
`SPX-PX6-CAL-GRID5-DEC-v1` and event `FED-PX6TX-ALL-CAL-REL5-DEC-train-v1`
cohorts. The latter retains the171 original-training documents with35 bars
through the decision anchor and six future targets, aligned to the pinned
corrected Qwen cache. Its price foundation ID is
`none+DistributionTransformer128x4~none~OrderedQuantiles`;
`[aux=joint]` and `[aux=detached]` specify whether outer-quantile loss gradients
enter the price representation. Both variants train the same width head.

The event architecture ID is
`Qwen3-Embedding-0.6B(frozen)+DistributionTransformer128x4(frozen)~EventTokenTail2~BoundedResidualQuantiles`.
It preserves the full immutable price foundation and adapts a copy of its last
two blocks with dense replay. `[text=semantic-zero]` denotes the separately
trained Metadata arm: all semantic channels are zero while token slots,
masking, ages, order, availability and event metadata match the Text arm.
This is a matched architecture control, not an event-free price baseline.
See the [frozen experiment design](../experiments/event-distribution-fusion-v1/README.md).

`Qwen3-Embedding-0.6B(frozen)+DistributionTransformer128x4(frozen)~EventTokenTail2(frozen)~BoundedResidualQuantiles`
is the opt-in copied-tail-frozen variant: event projections and readouts train,
while the copied tail and immutable foundation remain frozen. Its separately
trained `[text=semantic-zero]` partner retains the same slots and metadata.
See the [matched control protocol](../experiments/event-distribution-frozen-tail-v1/README.md).

`FED-PX6TX-ALL-CAL-REL5-DEC-dev-v1` retains the149 historically exposed
development documents from the EMB parity cohort, replacing history with
35 completed DEC bars through the decision anchor and preserving all six
future targets. The20/30-minute outcomes, identities and anchors must match
the EMB reference; full train/development physical support must be disjoint.
It is development evidence, not a new independent test.

`Qwen3-Embedding-0.6B(frozen)+PriceFeatures~First2048~Ridge` is the
corrected prefix-plus-price reference in `fed-qwen-truncation-train-v1`. Its
paired full-content architecture is the existing
`Qwen3-Embedding-0.6B(frozen)+PriceFeatures~TokenWeightedPool~Ridge`. Both
retain the same event metadata/availability and original-training EMB folds.

`FED-PX6TX-ALL-CAL-REL5-EMB-train-PARA170-v1` is the original-training EMB
cohort of 170 documents with recoverable builder-normalized paragraph spans;
the one document with unknown PDF-line boundaries is excluded in advance.
`Qwen3-Embedding-0.6B(frozen)+PriceFeatures~ParagraphTokenWeightedPool~Ridge`
and `Qwen3-Embedding-0.6B(frozen)+PriceFeatures~ParagraphPrefix2048~Ridge`
name the proposed full and prefix paragraph representations with the same price
and metadata inputs. [Protocol](../experiments/fed-qwen-paragraph-train-v1/README.md).

## Selected DEC original-training paragraph readers

`FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-v1` is the original171-document
DEC training cohort intersected with170 verified builder-paragraph documents,
excluding the one PDF-line fallback before fitting. The original114/57
fit/development membership is intersected rather than repartitioned; the
expected114/56 support and donor audit must pass. `fed-paragraph-reader-train-v1`
uses the existing frozen selected-DEC price states and the five previously
defined PriceOnly/MLP/attention architecture IDs. New paragraph content and
changed membership are a package relative to the older171-document chunk pilot.

## Fit-only policy-paragraph intervention subsets

`FED-PX6TX-ALL-CAL-REL5-DEC-fit-POLICY60-v1` restricts the original
114 fit events in `FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-v1` to60 statements
with one explicit policy-rate clause contained in one recovered paragraph.
`FED-PX6TX-ALL-CAL-REL5-DEC-fit-POLICY13-MATCH10-v1` restricts those60 to13
whose nearest distinct same-document paragraph differs by at most10% in cached
Qwen content-token count; ties use earliest paragraph order. These are fixed
training-input sensitivity subsets for `fed-text-semantic-counterfactual-v1`,
not source-certified benchmarks or independent price evaluation cohorts.

## Volatility-aware semantic innovation package (planned)

`none+VolatilityScaleTransformer128x4~none~OrderedQuantiles` is the paired global/local
causal-scale price architecture in `volatility-semantic-innovation-v1`; input clock,
raw targets and underlying DEC cohort remain unchanged.
`Qwen3-Embedding-0.6B(frozen)+VolatilityScaleTransformer128x4(frozen)~CurrentPriorInnovation~ExactNullResidual`
adds current/prior/change semantics above a separately frozen metadata reference.
Its exact-null construction and unbounded location are a new architecture, not a
rename of the previous bounded event tail. These are planned implementation IDs,
not executed or improved forecasts.

### SEP text-restoration input cohorts

- `FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-SEP16-v1`: the unchanged170 original-training events with audited SEP text blocks appended to16 existing paragraph banks.
- `FED-PX6TX-ALL-CAL-REL5-DEC-val-PARA142-SEP4-v1`: the unchanged142 later eligible events with four SEP additions, encoded only after the restored candidate freezes. Previously exposed development, not independent confirmation.

Architecture remains `Qwen3-Embedding-0.6B(frozen)+VolatilityScaleTransformer128x4(frozen)~CurrentPriorInnovation~ExactNullResidual`; only semantic input coverage changes.
