# Bounded Colab execution and durable experiment records

The first Colab attempt retains the seven fixed price recipes in the
[fresh-input protocol](../experiments/calendar-optimization-v1/README.md).
Use one L4 GPU, the same native-runtime fit/select cache for every arm, and a
newly trained reference. No original validation or independent test is opened.
The previously exposed 2018-May2019 development score remains a separate,
once-only step after all seven candidates are validated and frozen.

Before market training, verify native BF16 and memory using the actual backbone,
build and validate the input cache, and round-trip one hardware-only W&B artifact.
These are execution checks, not evidence of useful forecasts or convergence.

`scripts/run_calendar_optimization_campaign.py` applies an overall wall-clock
limit including setup, evaluation and logging. The outer watchdog reserves time
for finalization and notebook shutdown. Each recipe keeps its existing exposure,
optimizer-time cap and select-only stopping. A budget interruption creates no
completed metrics and remains resumable; never drop a failed candidate to select
from an incomplete list. The notebook must disconnect its own runtime after
completion or budget expiry; other coursework sessions must remain untouched.

Use the dedicated Colab secret `GSF_WANDB_API_KEY`; pass its value only through
the child process environment as `WANDB_API_KEY`. Never put a key in notebook
source, command arguments, saved configs or Git. The bootstrap creates or checks
the separate private `gs-fuse-research-reset` project and verifies an artifact
readback. All experiment runs use a deterministic campaign/recipe ID and retain
the source commit, input fingerprint, hardware, budget and stopping state.

The observer logs loss, train/select return MAE, gradients, exposure, rate and
timing. Checkpoint artifacts use an explicit file allowlist and a `latest` alias;
source data, full text and per-example predictions are not auto-uploaded. Uploaded
versions must finish before they are called durable. A sudden runtime loss can
roll back to the latest completed upload. Local checkpoints remain additional
copies, not a promise that Colab storage survives disconnection.

The execution environment pins W&B 0.24.2, matching the tested Python SDK
interfaces. W&B 0.31.2 changed its internal GraphQL interface and failed the
connection check before training; it is not used for this attempt. Install
dependencies in an isolated environment and reuse Colab's existing CUDA PyTorch.

Each collected attempt updates Research Home and the GitHub evidence registry;
reviewed aggregate results and export manifests are backed up in the existing
Drive Results folder. Keep the W&B run and artifact URLs with the same attempt
record so later collection starts from IDs, not a manual search. No claim of
forecast improvement is justified by logging, checkpointing or a completed job.
