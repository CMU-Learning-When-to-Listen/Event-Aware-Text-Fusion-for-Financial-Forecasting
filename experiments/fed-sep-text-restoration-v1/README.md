# Restored SEP text: bounded semantic-input repair

Status: completed. Native training ran200 passes and800 updates, selecting pass0; the fixed full refit and142-document frozen development comparison are complete. The [result pack](../../results/fed-sep-text-restoration-v1/summary.md) and [W&B cloud receipt](../../docs/updates/2026-12-02-sep-wandb-cloud-verification.md) preserve negative results. Independent historical availability certification remains incomplete; this is repeatedly exposed development.

## Question and limits

Some quarterly minutes omit the separately available Summary of Economic
Projections (SEP) appendix from the existing paragraph bank. On the original
170-document training cohort, append only validated, time-eligible SEP text
blocks to the existing semantic bank for the 16 affected training documents.
Keep every original paragraph vector and its order, every event and split,
metadata, prices, targets, weights, donor identity and age unchanged. The
remaining 154 documents retain their banks bitwise. Donor banks automatically
include a restored appendix only where the original strictly earlier donor rule
already permits that document. No claim is made that figures, images, tables or
the complete official document are fully represented, or that publication-time
availability is established without a document-specific audit.

For each appended block, retain the source release instant, official URL,
retrieval and content hashes, PDF comparison, block kind/order, validation
method and event-ID link in private provenance. Associate appendix material only with the later minutes-release event, never
the earlier SEP meeting or statement. The official minutes link and matching
released PDF support the same conditional publisher-availability assumption
as v1, including its +5-minute decision assumption; independent historical
web-timestamp certification remains missing. Exclude content whose publisher
evidence is after the minutes decision or does not match the source.
Explain unmatched blocks and table/footnote limitations; do not assert complete
source coverage. Failed, ambiguous and image-only material remains explicitly
unrepresented. Report actual eligibility before training.

## Fixed model and training

Reuse the completed v1 native LocalPrice and Metadata selected checkpoints, v1
synthetic gate, frozen model implementation, and the exact initial Text tensor.
The new semantic Text stage sees the restored training bank; price and metadata
stay immutable. Fit the existing 114 training events for 200 passes / 800
updates, batch32, seed0, the same optimizer, learning-rate schedule, all-six
median plus outer-pinball loss, autocast and raw target scales as v1. Select the
earliest minimum weighted 20/30-minute MAE among pass0 and every tenth pass on
exactly the same 56 selection events. Selection is exploratory and includes
zero correction. Compare with the fixed body-only v1 Text and Metadata on this
same 56, never infer independent confirmation from this selected comparison.
Save curves, actual paragraph counts, identity and source hashes, parameter
isolation, null equality, initial tensor equality and selected reload/replay.
W&B short run ID: `septext1`.

Refit the Text head from the same initialization on all 170 original-training
events with the newly selected complete pass count. Reuse the frozen full-data
LocalPrice and Metadata checkpoints, their calibration and 170-event scaler.
Use six batches per pass, five warmup passes / 30 updates and cosine over 200
passes / 1200 updates, stopping at the selected pass; no later outcomes influence
this count. Zero passes must produce and verify a complete zero-correction
checkpoint. W&B short run ID: `sepfxt01`. Freeze the full Text checkpoint and
all reused checkpoint hashes, event and patch audits, source, scale, selected-pass
receipt and initial/final tensor hashes before encoding the four later SEP
additions. Reusing frozen components is not a new price or metadata fit.

Only after this freeze, append eligible validated SEP blocks to the four later
paragraph banks, preserving all other eligible later inputs and their original
order. Create a separate, pinned prediction receipt before accessing isolated
outcomes, then score the already-exposed later cohort as repeated development.
Primary: restored Text versus the same Metadata, weighted 20/30-minute MAE;
report the paired body-only v1 predictions as contextual comparison, 5/10-date
paired 2000-draw exploratory intervals, and secondary all-six quantile metrics.
Keep the previous campaign's marker, predictions and results intact. Any change
conflates restoration of multiple SEP blocks and cannot establish which text
component caused an observed change. No independent validation, gain guarantee,
new model, tuning grid or source-completeness claim is implied.

## Implementation contract (proposed, not yet executed)

1. The patch producer supplies a private train-only manifest keyed by the
   original event ID, with ordered blocks, content hashes and release-time
   evidence. Separate the later-four payload and its content from native fit and
   selection. Approved Qwen tokenizer/model snapshot and framing match the
   existing paragraph encoder; encode only appended blocks, preserve long-block
   token/chunk rules, token counts and normalized finite embeddings.
2. A new preparation entry point verifies the original 170-pack/audit, all source
   and embedding pins, per-event count and identity. Construct a new ragged bank
   by copying old slices exactly then appending the corresponding restored
   vectors, with remapped offsets. Independently prove all non-bank arrays equal
   to v1 and every old per-event slice bitwise equal; verify no new donor or
   later/test data is read. Repeat the transform against the full-170 pack,
   preserving its separately refit metadata scaler. Store new private packs and
   complete audit receipts; do not overwrite v1 artifacts.
3. A separate native runner validates the v1 checkpoints and synthetic receipt,
   validates the patched pack and audit, then calls the existing `fit_stage`
   with stage `text`, frozen reference and independently tracked identity.
   Reinitialize under the same seed and assert the initial tensor digest equals
   v1 before fitting. The old CLI cannot be used unchanged: its original event
   hash and source checks are intentionally hard-coded. Do not monkeypatch them.
4. A separate full runner validates the patched full pack, original full price
   and metadata checkpoint chains, native restored selection and its source
   identity; perform the fixed-pass loop with the existing `batch`, `forward`,
   `weighted_parts`, `evaluate`, `null_check` and full-refit `lr_factor`
   helpers. The old full CLI/freeze helper hard-code the v1 pack and matching
   v1 source identities and cannot accept the augmented pack unchanged. Its
   freeze schema also needs a new campaign-specific wrapper, not edits to the
   old source or a misleading v1 provenance claim.
5. Tests must cover per-event slice preservation and order, 170-row/split and
   donor invariance, wrong source/timing/hash and extra-ID rejection, absence of
   later blocks before freeze, v1 initial tensor parity, frozen-reference and
   null equality after a training step, zero-selected-pass refit and replay, and
   refusal to score without a new completed frozen-prediction receipt.

The private event-keyed patch contains ordered narrative/table-text blocks, official
source links and hashes, and PDF-coherence diagnostics. The fixed training patch is
recorded in [the source audit](source-audit.json). Producer and native/full Text runners have passed focused review and tests.
The train-only encoder is entering execution; no new Text fit or later-patch
encoding has run yet.
