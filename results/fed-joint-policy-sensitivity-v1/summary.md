# Joint policy-text sensitivity: two fit cases

Two predeclared fit examples passed the three-way token-count gate and the original batch-of-eight encoder identity gate; the reported maximum vector discrepancy was zero. Recomputed predictions show that the selected TextNative model changed its 20/30-minute median by a mean absolute 0.002286 bp under the joint action/rate edit, versus 0.001891 bp under the `maintain`→`keep` wording control. Cached-versus-re-encoded prediction drift was exactly zero.

| Encoder difference from re-encoded original | Producer-reported mean cosine distance |
|---|---:|
| Joint action and target edit | 0.035945 |
| Wording control | 0.003498 |

The selected Metadata and zero-update TextStd32 models were exactly invariant for all six medians and quantiles. Independent analysis recomputed all saved prediction and interval-width differences and verified the selected checkpoint tensors. Original checkpoint loading materialized previously saved development fields, which were not used for selection. Token counts, encoder identity and embedding distances are taken from hash-verified producer records; changed vectors were not retained for independent recomputation.

These are two highly similar, non-independent fit cases. The joint intervention cannot isolate numeric and action components; the wording control is not guaranteed to be semantically inert. Source/vote consistency does not certify historical availability, hypothetical agreement, an actual policy surprise or an expected market direction. There are no returns, accuracy tests or independent confirmation here. Together with the earlier paragraph-removal controls, these two joint edits complete E05 as a bounded controlled sensitivity check. This status interprets the original task as requiring a check, not proof of semantic correctness or economic direction; it supersedes the earlier partial recommendation. The joint intervention cannot separately establish numeric and directional sensitivity or general text usefulness.

![Encoder and forecast sensitivity for two fit cases](figure.png)

The two panels use different scales. Encoder cosine distances are producer-reported; prediction changes were independently recomputed. Both are averages over two related fit cases and prediction changes also average the 20- and 30-minute horizons.
