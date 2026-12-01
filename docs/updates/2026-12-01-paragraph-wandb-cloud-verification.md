# Paragraph-batch W&B cloud verification

This batch verified12 finished records and59 artifact entries by cloud download and SHA-256 comparison to the staged source. Three records preserve the original offline H200 runs; nine are explicitly labeled post-execution imports of actual saved evidence, comprising five recorded reader curves and four aggregate evaluations. Aggregate imports contain no invented training history.

The source/cloud curve comparison covers663 rows and6,364 numeric non-system history values, with relative tolerance1e-6 and absolute tolerance1e-8. The four aggregate-only summaries were compared recursively using the same numeric tolerance and exact nonnumeric values. Cloud summary keys were read back using their flattened representation; original import scripts and source payloads were preserved. All44 imported artifact entries and15 original-run artifact entries matched source bytes. The [aggregate receipt](2026-12-01-paragraph-wandb-cloud-verification.json) pins the detailed private verification receipts.

This12-run batch excludes the older two frozen-tail records, whose cloud history, artifact bytes and original-run associations were verified but whose run-state API still returned HTTP500. That separate limitation remains [documented](2026-12-01-frozen-tail-wandb-verification-draft.md). No run history was rewritten to manufacture a finished state.

## Essential evidence backup

A999,922-byte archive of58 entries from source commit
151badb9724f65f0b3d37a409989d61cac056371 was uploaded to the existing Results and
Evidence folder. It contains public aggregates, the current report source and
one editable v6 presentation, excluding private data, predictions, embeddings,
weights, caches and stale export duplicates. Drive name, size and destination
were read back; remote payload SHA-256 was not independently downloaded.
The [receipt](2026-12-01-paragraph-essential-backup.json) records its local hash
and observed Drive URL.
