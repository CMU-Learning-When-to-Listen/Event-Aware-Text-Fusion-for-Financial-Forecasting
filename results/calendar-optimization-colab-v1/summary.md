# Fixed-input price optimization: Colab attempt

Owner: Nicole. Architecture: `none+Transformer128x4~none~none`.
Cohort: `SPX-PX6-CAL-GRID5-DEC-v1`. This is a new execution attempt of
`calendar-optimization-fresh-v1`, not a forecast-improvement result.

## Question and fixed comparison

Can the seven predeclared batch/rate/objective recipes improve time-forward
return MAE over a newly trained matched reference and TrainMedian? All recipes
use one native-runtime input cache: fit through 2015, select 2016–17, 35 historical
OHLC bars and six future positions at 5-minute spacing. Each recipe retains
its 60-epoch / 1,800 optimizer-second cap and select-only stopping rule.
The fixed recipe set, objective, architecture and input construction are unchanged.

## Verified execution state

- One NVIDIA L4, native BF16, 23,659,151,360 bytes device memory.
- Colab Python 3.13.16 and PyTorch 2.14.1+cu130; isolated W&B 0.24.2.
- Code pinned to `bef0b4a58f855611965e5b90f91ee5ab438b1a2a` before execution.
- Original price SHA-256: `6a873b1d72d27f9188c6bf12acb756775916be8ed9ff42d9e9dd98028f68de2a`.
- Uploaded private input ZIP: 4,983,730 bytes; SHA-256
  `ae2545b08d40712824dcabc8301a54fb62245eb49bf609ca81d71bfa80efbc38`.
- Private W&B project verified. A hardware-only artifact was uploaded,
  downloaded and checked byte-for-byte; the persisted run summary was also read.
- Native cache validation passed: 144,244 fit / 36,032 select windows.
- Three GPU smoke updates passed finite-gradient and exact save/reload checks;
  this is execution validation, not convergence or predictive evidence.
- Formal training started with the fresh `b2048-lr3e4` reference. The first
  complete training epoch and final results remain pending.
- Native cache manifest SHA-256:
  `dadec491cf43ff4345d2b02cf6fe783220eaa09dcc72b42b8e406560ff84e567`.

Campaign group: `gsf-colab-20261130-l4-v1`.
[Session record](https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset/runs/a1faf87d466451e79a046b51).
[Connection evidence](https://wandb.ai/nicolely-carnegie-mellon-university/gs-fuse-research-reset/runs/connection-503bd1d1155fc618).

The connection artifact is `connection-503bd1d1155fc618-hardware:v0`,
SHA-256 `503bd1d1155fc6181f9b6b56d8d2998ac8a17f2e804e8328b53f965b22091788`.
The session retains one absolute deadline, at most eight hours including setup.
The notebook supervisor stops only experiment descendants and disconnects its own
runtime; it does not disconnect other coursework. Budget-interrupted candidates
remain incomplete. Device time is not an exact guarantee of billed compute units.

## Evidence and limits

W&B receives allowlisted configs, curves, metrics and checkpoints. Raw prices,
texts and per-example predictions are excluded. Completed checkpoint uploads
are recoverable by stable run ID; a sudden interruption may lose newer local work.
The aggregate evidence artifact and GitHub/Research Home status are separate
from the full checkpoint artifacts. Drive receives reviewed aggregate exports.

Only after all seven candidates pass identity/checkpoint validation can the
select winner and reference be evaluated once on the already-exposed 2018–May2019
development period. This period is not independent confirmation. No original
validation/final-test labels are opened. Logs, smoke success or completed training
do not establish convergence or useful forecasts; those require the actual curves
and matched results. Incremental text value remains unestablished.

## Implementation corrections retained

The first isolated environment creation lacked bundled ensurepip; it was
recreated without pip and installed using the host pip's explicit target Python.
W&B 0.31.2 changed the internal GraphQL API; the tested 0.24.2 SDK is used.
The generic SDK project fragment omitted privacy, so access is queried explicitly.
A persisted summary briefly lagged an already-verified artifact; the bootstrap
now performs bounded fresh-API reads. These happened before market training.
