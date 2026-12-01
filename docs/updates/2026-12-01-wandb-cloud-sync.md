# Verified experiment cloud synchronization

All ten completed December1 runs in the [receipt](2026-12-01-wandb-cloud-receipt.json) are now stored in the existing private W&B research project. Every run was re-opened through the service API: state finished, a nonempty metric summary and a history sample were verified. Every expected artifact content SHA256 was checked against bytes downloaded from the service. Original histories and artifact records were synchronized; these are not replacement training runs.

The dedicated notebook secret was used in a CPU-only authentication/transfer session. It was not printed, added to the repository or copied to the execution host. The CPU session was disconnected after the final readback. Training remains on Nicole's personal GPU resource.

The first SDK0.28.1 beta-sync attempt returned success before the expected artifacts were present. Verification caught this; legacy compatibility synchronization of the original SDK0.23.1 logs completed the transfer, followed by artifact and later service-index readback. Early API snapshots had temporarily empty summaries or running states; the final receipt records finished states, nonempty summaries and retained histories. An exit code alone was not used as proof of synchronization.

This changes tracking and artifact availability, not the scientific outcomes or independent-confirmation status. Historical protocol notes describing offline operation remain valid descriptions of execution time; the current registry links the subsequently verified cloud records.
