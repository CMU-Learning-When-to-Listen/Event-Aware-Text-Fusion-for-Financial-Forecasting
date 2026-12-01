# Paired framing, training-only reader selection

Run ID: `fed-qwen-reader-train-v2`. This is a bounded inherited-price diagnostic,
not final model selection, final refitting or independent confirmation.

Use the two completed H200 training caches from `fed-qwen-framing-train-h200-v2`,
the identical171-document price cache, and the inherited EMB depth4 checkpoint
SHA256 `861c4c06d69bad815d6cf6b6cb79b12ed1f1319961262f021b847722addbb3c6`.
That checkpoint fits dense prices through2015 and selects on2016–2017; it is
not relabeled as the later fresh price-comparison winner. This comparison
isolates framing within the inherited price representation.

Use `scripts/run_fed_joint_reader_pilot.py --selection-only` with a distinct
`--run-id` and output directory for each cache. First run `--audit-only`, inspect
the emitted identities, chronology and source hashes, then pass that exact
audit SHA256 to fitting. The input directories contain train files only.
The new mode must never open validation price, text or embedding files and must
return after writing the five inner selections. Final refit and the old pilot's
validation path are excluded.

Keep the historical five arms, initialization, full-batch updates, stopping and
architecture settings unchanged: PriceOnly, MLP-Metadata, MLP-Text,
Attn-Metadata and Attn-Text. Use pre2018 fitting and the existing purged
2018–May2019 training-period development split. Only20/30-minute returns
supervise the heads, with equal-release-instant MAE and the inherited fixed
scale. Update0 remains eligible. Each arm has a600-second safety cap; the
overall paired CPU process has a3300-second cap inside a60-minute scheduler job.

Report every arm and complete curve. PriceOnly and both metadata-arm curves
must agree across caches within numerical tolerance; a discrepancy blocks a
framing attribution. Compare text and its matched metadata partner within each
policy. Do not choose the framing policy from development results: the default
policy is the predeclared corrected input contract and raw content is its
control. A selected zero-update correction is retained and reported.

These training-period development data have prior project exposure, and the
five architecture arms have different effective capacity. No new generalization
or statistical-significance claim follows from their selected minima. A useful
nonzero candidate still needs the later locked comparison and confirmation
gates. Do not unfreeze the backbone or run final refitting automatically.
