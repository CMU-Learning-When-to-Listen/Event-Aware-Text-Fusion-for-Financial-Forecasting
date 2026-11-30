# Model selection, final refitting and confirmation contract

Status: an execution contract, not a completed training run or permission to open
reserved outcomes. This fixes the ordering of remaining work under the
[research reset plan](NEXT_PHASE_PLAN.md). Independent confirmation coverage and
the final candidate are still unresolved.

## Preserve the question and distinguish development from confirmation

The price endpoint is mean six-horizon cumulative log-return MAE in basis points
at +5/+10/+15/+20/+25/+30 minutes. The existing event-text comparison retains
the equal mean of +20/+30-minute MAEs with inverse-document-count-per-release-
instant weights. Changing the event endpoint to all six horizons would require
a separately declared comparison before fitting; it cannot rescue a failed
20/30-minute result. Risk pinball loss remains a separate question.

The 2014–May2019 expanding price periods and the repeatedly examined historical
validation period are development evidence. Neither becomes independent because
a new runner, architecture, asset name or cache is introduced. The reserved Fed
period also requires the documented project-wide price-support exposure audit.

## Required order

| Step | Permitted information and fixed decision | What must not happen |
|---|---|---|
| 1. Price recipe selection | Run the finite batch/LR/loss comparison using fit through2015 and select2016–17; freeze the complete candidate list, source, scales, support, winner and training exposure. | Do not choose a recipe on 2018–19 score or a later event validation result. A finite cap does not certify convergence. |
| 2. Price representation for head development | Use a price checkpoint whose fitting and selection end before the head-development period. A separately declared refit through2017 may use the locked recipe and exposure; the existing earlier checkpoint remains a distinct reference. | Do not pretrain on 2018 targets and then use the same 2018 events as unseen head-development examples. Do not silently replace the checkpoint in a saved comparison. |
| 3. Text and joint-reader selection | Freeze the model-default text input policy, text membership/cutoffs, architecture and matched price/metadata partners. Fit on earlier event dates and select stopping on later original-training dates with full support purge. Include the zero-correction reference. | Do not pick content length, fusion, a favorable event type or stopping from the repeatedly used historical validation period. A zero-update selection is not evidence of absent language information. |
| 4. Final refit | Only after price recipe, text policy, reader structure and stopping/exposure rules are locked, refit on all permitted original-training data. Refit scalers there, regenerate embeddings/price features for the selected checkpoint, and train the reader for the frozen exposure. | Do not reuse reader weights or cached states from a different price checkpoint, input normalization or text policy. Do not perform fresh checkpoint selection against a later exposed or reserved period. |
| 5. Confirmation | Freeze the final candidate, price-only and event-metadata references, text controls, exact cohort, availability assumptions, primary contrast, effect threshold and date-block analysis before opening confirmation outcomes. | Do not score an incompletely audited source, label a proxy ETF as cash SPX, or change exclusions after observing errors. |

Final refit is not yet executable merely because this table exists. Its manifest
must name immutable checkpoints and input fingerprints and specify whether its
budget is full passes, optimizer updates or examples seen. A selected number of
passes transfers as passes; an update budget cannot silently change its sample
exposure when the training population changes. If a time cap interrupts the
declared exposure, preserve the incomplete attempt and report it as incomplete.

## Evidence and acceptance

Before evaluation, record model/cache hashes, the exact price and text information
sets, all support intervals, fit-only preprocessing, loss units, event weights,
checkpoint/exposure rules and prediction conversion. Match each contrast by
event or price anchor and target, not just by aggregate row count. Retain paired
forecasts privately; publish aggregate errors, uncertainty, source and limitations.

The corrected Qwen cache has a separate ID and output directory; it must not
overwrite the historical no-special-token cache. Historical encoder results remain
valid only for their recorded custom protocol. Modern pretrained checkpoint
availability and possible historical training contamination must be reported.
For a new later cohort, distinguish when the actual encoding artifacts became
public from a README date or an unverified training-data cutoff.

Information timing has explicit evidence levels. A present-day official historical
release with a body date/time is useful evidence, but its current-byte hash is
not proof of the exact release-day bytes. State the assumption and unresolved
version evidence. A planned release date alone is not an actual release date.

The final independent set must have no shared input or target price support with
any previously scored campaign. Multiple documents at one release, overlapping
windows and correlated assets do not create independent news events. Assess the
conditional precision of the frozen primary comparison before claiming that a
negative result excludes a practically worthwhile effect.

No useful nonzero text candidate has passed these gates yet. Price MAE failing to
beat Persistence does not mathematically rule out independent text information;
it does require an honest baseline assessment. Conversely, a small development
improvement does not clear independent confirmation or establish profitability.
