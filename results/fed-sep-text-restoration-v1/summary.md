# SEP text restoration: repeated-development result

Restoring source-linked SEP text did not yield a selected text update. The text head completed 200 passes and 800 updates, but the 56-event selection set chose pass **0**. Its selected state is exactly the earlier v1 text initialization, and the full 170-event refit therefore also ran zero passes. On 142 repeatedly exposed later-development events, restored Text and Metadata are exactly equal; the zero gain and zero-width paired interval are algebraic consequences, not proof that text generally lacks information.

The 114-event fit MAE at 20/30 minutes fell from 27.129 bp at pass 0 to 2.320 bp at pass 200. Over the same passes, selection MAE rose from 13.652 to 15.241 bp. This is fit-versus-reused-selection behavior, not an independent generalization estimate.

| Reused later-development forecast | 20/30 MAE (bp) |
|---|---:|
| GlobalPrice | 18.513250 |
| LocalPrice | 18.118385 |
| Metadata | 18.118385 |
| BodyText | 18.118385 |
| Text | 18.118385 |
| Persistence | 18.525132 |

Text versus Metadata gain: 0.000000 bp; Text versus earlier body-only Text gain: 0.000000 bp. Complete 5/10-date intervals, all-six pinball, coverage and other baselines are in [metrics](metrics.json).

The added training source contains 16 source-linked documents and 1,134 embedding chunks; earlier paragraph vectors and all non-text input arrays were independently verified unchanged. Later text restoration covers four eligible documents. Current source HTML/PDF consistency does not certify exact original release-time bytes, figures were not transcribed, and the same development periods were repeatedly used. The result does not establish independent confirmation, usefulness or uselessness of language, or profitability.
