# December 7: report source and local evidence preservation

Nicole requested publication of valuable local-only material before future laptop cleanup. The audit used current remote main `e898d5f1a63ec9cee98415e57e3eaabc084a73c9` and a separate worktree. No local source folder was deleted or reset.

## Preserved material

- [Current first-pass report](../../report/final/first-pass-2026-12-07/README.md): full manuscript, separate rubric/editorial review, Google Docs source revision and rendered PDF.
- All six report figures in SVG, PNG and vector PDF, together with plotted values, generating code and the reusable graph-style skill.
- Fifteen original numeric training histories under the existing `volatility-semantic-innovation-v1`, `fed-sep-text-restoration-v1` and `event-distribution-fusion-v1` result directories. The [index](../../report/final/first-pass-2026-12-07/training-curve-index.json) contains source identity/status hashes, code commits and file checksums. All fifteen source files matched their captured mirror manifests.
- Five [historical recovery snapshots](../../archive/local-recovery-2026-12-07/README.md) from older resident checkouts. They remain isolated from active source and carry explicit historical status.

The recovered Text history contains 21 recorded MAE measurements at passes 0, 10, ..., 200. It supports the updated Figure 4, whose selected checkpoint remains pass zero. This is recovery of existing evidence, with no new training or market evaluation. The earlier complete per-run optimization logs were not required to produce the original endpoint summaries; they are now available for future plotting and review.

## Already represented remotely

The audit checked 158 candidate source/history files outside dependency and cache directories. Many local operators are environment-specific staging wrappers around existing repository code. They were not copied into the active implementation. The combined remote dense-price curve already contains the local grid-5 subset. Existing foundation, event-selection, paragraph-reader and frozen-tail result packs also contain their relevant curve values; they were not duplicated merely because the original local JSON had a different byte layout.

Among 85 resident differences from current main in five historical checkouts, 67 exact blobs appeared in the available remote-history inventory. Additional differences match their old committed versions or have been superseded by current records. All experiment IDs in the inspected historical registry are represented in the current registry.

## Limits of this preservation pass

Four older checkouts include iCloud-only placeholders, and their full Git inspection timed out. The audit could examine resident files and branch metadata but could not certify every cloud-only file or the complete old alignment commit. The recovery snapshots preserve the useful resident material found there. **This is not a blanket deletion clearance for those checkouts.**

Raw market/text inputs, per-event outcomes and predictions, model checkpoints, package caches, authentication files, private class-discussion exports, temporary renderings and provider-specific operator files are outside the public Git archive. Earlier cloud receipts remain valid within their recorded scope; no new claim is made that every large local file has an off-device backup.

## Verification

The report was read back from its Google Docs revision, with the first-author order and source links preserved. All 20 PDF pages and the revised curve were inspected. The archive verifier checks file hashes, finite numeric curve contents, mirrored-source agreement, six figure sets and pass-zero selection. Registry validation uses the existing repository command. The paper and results remain drafts with the scientific limitations already stated in their source records.
