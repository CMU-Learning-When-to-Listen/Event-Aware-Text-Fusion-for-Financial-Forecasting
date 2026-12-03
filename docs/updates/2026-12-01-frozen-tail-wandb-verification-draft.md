# Frozen-tail W&B verification (partial)

The two original offline runs were synced using the legacy sync command. Each cloud history returned 201 rows with 201 unique steps. Comparing all numeric, non-system source-history fields by step found 2,043 values per run and no missing or mismatched values (relative tolerance 1e-6, absolute tolerance 1e-8). Timing, system, and nonnumeric fields were outside this comparison.

The two named cloud artifacts have the same manifest digests and entry names as their respective offline records. All five entries per artifact were downloaded and their SHA-256 hashes matched the staged source bytes, ten files in total.

Each cloud artifact’s `createdBy` field identifies its corresponding original run, independently confirming both associations. Verification remains partial: the cloud API returned HTTP 500 for run state in both the individual-run and filtered-list queries, so the `finished` state was not independently confirmed. The direct run-to-artifact listing also returned HTTP 500. The original offline logs remain unchanged.
