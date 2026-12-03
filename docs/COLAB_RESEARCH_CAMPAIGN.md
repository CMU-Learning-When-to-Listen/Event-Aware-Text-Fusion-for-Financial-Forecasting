# Bounded Colab execution and durable experiment records

## November 30 execution failure and prevention

The seven-recipe price session finished and its uploaded evidence was recovered.
The subsequent text-encoding attempt never launched: the native desktop control
path could not find Chrome or Finder windows while selecting its input ZIP.
The exact operating-system cause remains unverified. Resetting the UI controller
did not restore it. This is not evidence of GPU exhaustion or a failed price run.

The workflow had a separate, verified fault: its watchdog started only inside
`launch`, leaving package setup, authentication and manual upload unguarded.
The new [guard bootstrap](../notebooks/colab_guarded_session.ipynb) embeds the
tested standard-library supervisor so its first cell needs no downloads,
credentials or package installs. Run that cell immediately after allocation.
It requests release of its own runtime if no experiment starts within ten minutes
and retains a fixed 90-minute session deadline after an experiment starts. These are
wall-clock bounds, **not** an exact compute-unit limit. Check the reserved-credit
floor before allocation. Starting the first cell still requires a working
notebook connection; merely allocating a GPU does not install a watchdog.

Subsequent setup must retain `GSF_SESSION_GUARD` and `GSF_SESSION_DEADLINE`.
Pass both to the existing launcher:

```python
launch(work, source, code_commit, GSF_SESSION_DEADLINE, env,
       command=command, archive_name=archive_name,
       session_guard=GSF_SESSION_GUARD)
```

Do not rerun setup with a new deadline. The guard cancels the setup timeout only
when the launcher accepts the experiment; the original session deadline remains.
Process-start failures also schedule runtime release. The bounded download grace
does not extend that deadline. Runtime release is retried after an exception,
but a killed kernel or an unavailable runtime-management service can defeat this
notebook-local guard. A live-GPU failure drill remains unexecuted; CPU tests cover
the timeout/launch race, cleanup, retry and deadline-preservation paths.

This change protects future launches, not the earlier already-allocated runtime.
It does not yet eliminate manual input upload or implement a cross-session work
queue. Before another unattended campaign, stage private inputs for authenticated
download, verify durable artifacts between stages, and prepare all authorized
stages in one bounded command. Keep unblocked CPU research separate from any UI
failure. Do not claim an always-on research controller is already installed.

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
