# Paired Qwen input framing: reused-development follow-through

This bounded follow-up completes the missing downstream check of D02. It does
not create an independent test. Encode the same149 previously exposed validation
texts under `raw-content-v1` and `model-default-v2` on one H200, with the same
pinned97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 model,1024-content-token chunks,
batch8, BF16 and last-nonpadding-token/FP32-L2 pooling. Only input framing changes.
The wrapper opens val.jsonl text only, never market outcomes or test files.
The two171-document training caches already exist from the matched H200 run;
their environment, model/content hashes and array ordering must match this pair.

The fixed downstream family is the existing train-only Ridge price/metadata,
full-text and past-change comparison, with alpha1/100/10000 selected using the
same three expanding support-purged original-training folds. No new candidate
or tuning rule will be selected on validation. Preserve inverse-document-count
per-release-instant weights and equal20/30-minute cumulative-return MAE in bp.
Fit-only standardization, metadata availability, price features and past-donor
rules are identical across input policies. A training/selection receipt and
frozen full-training heads precede opening the separated development target file.
The same149 development outcomes may then be scored once per frozen policy.
Compare matched no-text controls, policy contrasts and text-vs-metadata gains;
report5/10-date exploratory block intervals without multiplicity claims.

Before fitting, freeze the reviewed downstream adapter and fingerprints of the
training caches, event-price inputs, text metadata and encoder outputs. This
encoding protocol authorizes no neural refit, held-out evaluation, new cohort,
price-clock replacement or hyperparameter expansion. If either input policy
fails its identity checks, stop dependent scoring and preserve the failure.

One single-H200 encoding job has a1800-second process cap inside a35-minute PBS
allocation. Scheduler ownership and phase receipts make it independent of the
desktop connection. Follow-through fitting/evaluation is a separate bounded CPU
process. Source versions, private arrays, selections and paired predictions are
retained; only aggregate evidence is published. Historical text versions,
bar-label convention, modern encoder contamination and reused development
outcomes remain limitations even if this comparison improves.
