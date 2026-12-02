# SEP text restoration: W&B cloud delivery verified

Both original training runs are finished in the [private project](https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset). The native-text run has 201 source and cloud history rows; 643 non-system numeric values were compared by step with relative tolerance 1e-6 and absolute tolerance 1e-8. The full-text run has zero history rows in both its original offline log and the cloud; its original learning curve is included in its verified artifact. No history was invented.

All 12 original artifact entries were downloaded and matched to their source SHA-256 values, which were also checked against the transfer manifest. Non-numeric history values and system timing fields were not exhaustively compared. [Per-run receipts and hashes](2026-12-02-sep-wandb-cloud-verification.json) are available here; the run links require project membership. This verifies delivery, not forecast improvement.
