# Full-refit E04 content controls: frozen proposal

Status: prepared for review; no new predictions or scores. This is a repeated-development sensitivity of `event-distribution-full-refit-v1`, not independent confirmation or model selection. The only weights are the frozen joint Text and Metadata checkpoints; no training, new encoding, test cohort, or fresh outcomes are used.

Run three conditions for the same 149 exposed development documents: real; semantic-zero on every valid current and past chunk with slots/masks/ages/metadata/prices retained; and past-only donor replacing current chunk vectors only, leaving past tokens untouched. A donor must have the same event type and chunk count and strictly earlier release and text cutoff; its release plus five minutes must precede the target cutoff. Select the most recent eligible release, breaking equal release ties by lexicographically greatest event ID. The deterministic metadata-only mapping uses all 320 existing train/development documents without outcomes; 142 targets match, seven do not. Unmatched predictions retain real current vectors and are excluded only from the donor contrast. No truncation, repetition, interpolation, or replacement of ages or metadata is permitted. The donor is historically available only under the existing cache timing assumption; historical text versions remain uncertified.

First run `scripts/event_distribution_full_content_controls.py mapping` with the hash-pinned existing feature pack and train/val JSONLs, writing an exclusive private mapping. Record its SHA-256 before `predict`. Predict checks the frozen source snapshot separately from current inference files, requires the actual model-forward and chunk-builder sources to match, remaps metadata with the frozen full-refit scaler, and requires exact replay of both joint arms' 149 median and quantile predictions in original BF16 batches of 32. Metadata-arm real, zero and donor outputs must be elementwise identical. Prediction reads no labels and writes all condition predictions before a hash-pinned receipt; the receipt records distinct training and inference source hashes. Freeze the mapping, predictions and receipt before any scoring.

Run the independent `scripts/score_event_distribution_full_content_controls.py` only with that frozen receipt and mapping hashes. It validates provenance, predictions and exact reference replay before creating its own exclusive campaign-local scoring guard and first opening the hash-pinned existing 149 development labels. Score mean 20/30-minute absolute error with existing inverse-documents-per-instant weights: real versus semantic-zero on all 149, and real versus donor on the identical 142. Positive paired gain means real has lower error. Report weighted MAEs and 2,000 seeded circular 5- and 10-date block percentile intervals; preserve existing original weights on the 142 subset and normalize within it. This does not reselect an architecture or change the original once-only scoring marker. Do not choose events or variants after viewing outcomes.

The target-free mapping and prediction receipt are private; publish only aggregate counts and results. Uncertainty is exploratory with no multiplicity adjustment. Replacement changes semantic content while holding the receiver's metadata and ages fixed, so it measures model sensitivity, not a plausible historical document or causal value of news.

## Operator interface

The files under `CAMPAIGN_DIR` are private. Establish `mapping.json` once; pass its externally computed SHA-256 to prediction and scoring. `TRAINING_SOURCE_ROOT` is the preserved full-refit source snapshot, not the inference checkout. The prediction command insists on `CAMPAIGN_DIR/predictions`; the scoring command insists on `CAMPAIGN_DIR/score` and creates `CAMPAIGN_DIR/development-scoring-started.json` exclusively.

```sh
python scripts/event_distribution_full_content_controls.py mapping \
  --features FEATURES_NPZ --train-jsonl TRAIN_JSONL --val-jsonl VAL_JSONL --out CAMPAIGN_DIR/mapping.json
python scripts/event_distribution_full_content_controls.py predict \
  --features FEATURES_NPZ --train-jsonl TRAIN_JSONL --val-jsonl VAL_JSONL \
  --freeze FULL_FREEZE_JSON --manifest FULL_MANIFEST_JSON --audit DEVELOPMENT_AUDIT_JSON \
  --old-freeze EARLIER_FREEZE_JSON --reference ORIGINAL_PREDICTIONS_NPZ \
  --ref-receipt ORIGINAL_PREDICTIONS_RECEIPT_JSON --training-source-root TRAINING_SOURCE_ROOT \
  --mapping CAMPAIGN_DIR/mapping.json --mapping-sha256 MAPPING_SHA256 \
  --out CAMPAIGN_DIR/predictions --budget-seconds 300
python scripts/score_event_distribution_full_content_controls.py \
  --freeze FULL_FREEZE_JSON --manifest FULL_MANIFEST_JSON \
  --reference ORIGINAL_PREDICTIONS_NPZ --reference-receipt ORIGINAL_PREDICTIONS_RECEIPT_JSON \
  --mapping CAMPAIGN_DIR/mapping.json --mapping-sha256 MAPPING_SHA256 \
  --receipt CAMPAIGN_DIR/predictions/frozen-predictions.json --receipt-sha256 RECEIPT_SHA256 \
  --predictions CAMPAIGN_DIR/predictions/predictions.npz --labels EXISTING_DEVELOPMENT_LABELS_NPZ \
  --out CAMPAIGN_DIR/score
```

Prediction is a review-gated future action, not performed by this preparation. The scoring command may be run only after the complete prediction receipt and mapping hashes are frozen; a failure after guard creation requires explicit review rather than deleting or reusing the guard.
