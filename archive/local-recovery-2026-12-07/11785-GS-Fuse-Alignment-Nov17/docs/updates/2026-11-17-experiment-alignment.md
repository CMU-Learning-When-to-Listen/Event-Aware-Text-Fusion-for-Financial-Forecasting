# Experiment alignment — November 17, 2026

This note reconciles GitHub main at `bb09396`, the team's November 16 messages
provided by Nicole, and live Delta accounting checked November 17. Scheduler
states are a dated snapshot. Check them again before changing a campaign.

## Data preparation and code verification

The data progression was the original split, C1 with purged price-window
boundaries, then screened C1 excluding 883 suspect article IDs. The screened
snapshot contains 6,167 training, 2,302 validation, and 2,236 test events. The
[dataset audit and version record](2026-11-13-return-ablations.md) establish its
read-only copy, fingerprints, zero price-bar overlap across splits, and return
transforms for every event and Stage 1 window. Retained publication times
remain unknown.

Adaeze's cumulative return target and gate supervision add task and model
changes on that screened population. R0–R3 vary direction loss, gate target,
and the last-value shortcut. They all use the same dataset version.

The return implementation merged in PR #8. Nicole's later smoke used branch
commit `10df7b44c8a1068de330a79d213aac717951a8ce`, which includes the launch-time
passing-audit verification path. Delta job `24053599` completed with exit
`0:0` in 7:26. It trained on 16 events for one epoch in each stage, then
strictly reloaded the selected checkpoint and evaluated eight test events.
Paired job `24073680` completed with exit `0:0` in 12:04, reloaded the same
checkpoint, and saved eight aligned real-text, three shuffled-text, zero-token,
fixed-gate, and strict-TS predictions plus CPU analysis.

Nicole's artifacts remain under
`/work/hdd/bjjg/gs-fuse/runs/nicole/return-v1/` in `smoke-v1/` and
`paired-smoke-v1/`. The paired files are `zeroed_article_tokens.npz` and
`zeroed_article_tokens.analysis.json`. Its branch commit and these execution
checks should be distinguished from Adaeze's submitted main-based campaign.
Small smoke metrics support execution checks. Full training supplies the
forecasting comparisons.

## Current Delta ownership and state

| Owner and purpose | Jobs | November 17 state |
| --- | --- | --- |
| Nicole screened price training | 23840368 | Pending for priority |
| Nicole screened price evaluations | 23840369, 23840370 | Pending on training |
| Nicole return smoke and paired smoke | 24053599, 24073680 | Both completed, exit 0 |
| Adaeze frozen R0–R3 campaign smoke | 24055019 | Completed, exit 0 |
| Adaeze R0–R3 training | 24055020–24055023 | All pending for priority |
| Adaeze R0–R3 full controls | 24055024–24055031 | Pending on dependencies |
| Joye-account older baseline/MoE/Q-Former and evaluation | 23693708–23693711 | Training pending for priority, evaluation pending on dependency |

Adaeze's campaign is pinned at
`e051195ce50f496c8877f724e8dc16a28c0ff6b8` and its job record is
`/work/hdd/bjjg/gs-fuse/runs/adaeze/return-r0-r3-v1/job_ids.env`.
Follow the [R0–R3 runbook](../ADAEZE_R0_R3_DELTA_RUNBOOK.md) for the submitted
experiment definitions. The team's owner instruction is to preserve this
campaign. Changes require coordination with the owner. Nicole's three price
jobs support the separate price-versus-return package comparison.

Jessica reported no queued jobs in her own account. Her historical Q-Former
results merged in PR #6 and are recorded in the
[historical padding study](../../analysis/qformer_padding/PADDING_FIX_OLD_SPLIT_RERUN.md).
The jobs visible under Joye's account have separate ownership and need their
owner's decision about their continued purpose.

## Dataset comparisons and additional GPU capacity

Nicole's intended scientific question includes the effect of the earlier
split and data-screen changes on full training. Preserved data versions make
that study possible, but preservation alone does not define its experiments.
The existing R0–R3 campaign tests return-design components on screened C1.
The queued screened price run supplies one price-task reference. Full matched
runs comparing the earlier data versions have yet to be specified and executed.

Before launching a data-version study, record each hypothesis, the two exact
manifests, forecast task, fixed architecture/loss, training budget, seed, and
an evaluation population suitable for that claim. Changing the test population
also changes what a score measures. Historical original-split results may
include cross-split overlap and remain historical evidence. A common held-out
comparison requires checking that neither training population has seen its
price windows or articles.

Nicole has offered additional GPU execution capacity. She manages this route
for the team. Teammates can provide a committed script/configuration, exact
commit, comparison question, input versions, and resource requirements.
Nicole can run it and return results and shared artifact locations. Account
access details and credentials stay in her local instructions.

A proposed migration of Nicole's three price jobs can reduce the Delta queue
once the replacement environment, data identity, and job configuration are
verified. Record the replacement experiment and scheduler IDs, then coordinate
retirement of the superseded jobs. The exact migration and data-version run
matrix remain decisions to make. No queue changes were performed for this note.

For Jessica's next Q-Former run, use the screened frozen inputs and R3 forecast
and training settings. Compare against cross-attention R3 on the same code,
GPU environment, seed, budget, precision, and evaluation events, changing the
fusion architecture. If Nicole runs it on the additional GPU resource, prepare
an R3 reference there as needed to keep that comparison controlled. MoE is a
separate architecture comparison. Agree which owner submits each before launch.
