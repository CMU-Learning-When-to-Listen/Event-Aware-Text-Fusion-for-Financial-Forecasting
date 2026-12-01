# Event-distribution W&B cloud verification

The 10 event-distribution foundation, adaptation, and refit runs and the six full-refit runs were synchronized to a private W&B project. All 16 runs were observed in the `finished` state. All 36 recorded artifact entries were downloaded and their SHA-256 values matched their respective source files.

The source offline histories contain 1,176 records across the 16 runs; the cloud scan returned 1,176 records with matching per-run counts and unique step counts. Comparing 11,594 numeric, non-system values by `_step` found zero missing values and zero differences using relative tolerance 1e-6 and absolute tolerance 1e-8. Neither source nor cloud scans had duplicate steps. The comparison excludes underscore-prefixed system and timing fields, nonnumeric history, summaries, and other run files.

Two foundation artifacts in the first batch required supplemental uploads attached to their original runs after a source SDK artifact identifier collision. The source offline logs were preserved; no training history was recreated. The [machine-readable receipt](2026-12-01-event-wandb-cloud-verification.json) records run-level counts and the full-refit checkpoint hashes.

The [essential aggregate backup](https://drive.google.com/file/d/1qjGTJkgE7L2b9baM54laCMOL0ny-dLnM/view?usp=drivesdk) contains 15 result and report-source files from published commit `2dc00de2c591ec89217c3a5aba19e3d4ab05a417`. It is 241,320 bytes; destination, filename and size were verified by Drive metadata readback. Local ZIP SHA-256 is `4d4bec00ac36f43f67cbab08f286edeb02429ffa6cd7104f399fdbe51bd3e127`; a remote byte checksum was not verified. Raw data, model weights, caches and duplicate PDF/PPTX exports were excluded to conserve Drive capacity.
