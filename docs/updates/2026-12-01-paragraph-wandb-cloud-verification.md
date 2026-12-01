# Paragraph-batch W&B cloud verification

This batch verified12 finished records and59 artifact entries by cloud download and SHA-256 comparison to the staged source. Three records preserve the original offline H200 runs; nine are explicitly labeled post-execution imports of actual saved evidence, comprising five recorded reader curves and four aggregate evaluations. Aggregate imports contain no invented training history.

The source/cloud curve comparison covers663 rows and6,364 numeric non-system history values, with relative tolerance1e-6 and absolute tolerance1e-8. The four aggregate-only summaries were compared recursively using the same numeric tolerance and exact nonnumeric values. Cloud summary keys were read back using their flattened representation; original import scripts and source payloads were preserved. All44 imported artifact entries and15 original-run artifact entries matched source bytes. The [aggregate receipt](2026-12-01-paragraph-wandb-cloud-verification.json) pins the detailed private verification receipts.

This12-run batch excludes the older two frozen-tail records, whose cloud history, artifact bytes and original-run associations were verified but whose run-state API still returned HTTP500. That separate limitation remains [documented](2026-12-01-frozen-tail-wandb-verification-draft.md). No run history was rewritten to manufacture a finished state.
