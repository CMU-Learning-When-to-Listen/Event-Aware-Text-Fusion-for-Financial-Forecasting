# Policy-paragraph sensitivity: fit-only Phase A

Zeroing the policy paragraph changed TextNative’s median prediction by a mean 0.008374 bp across 60 fit documents (average over 20 and 30 minutes). In the fixed 13-document subset matched within 10% of cached original token count, mean absolute changes were 0.008548 bp for policy zero, 0.005932 bp for matched-paragraph zero and 0.001819 bp for swapping the two slots. Full distributions and interval-width changes are in [metrics.json](metrics.json).

Metadata and the selected zero-head TextStd32 arm were exactly invariant for median and quantiles. Token matching applies to the original paragraph content-token counts; zeroing and swapping are artificial interventions, and the matched paragraph is not assumed meaningless. These are in-sample fixed-checkpoint sensitivities, not effects on market forecast accuracy, proof of semantic understanding, or a market-direction test. Numeric and directional edits remain untested; E05 remains partial.

No outcomes were loaded during inference. Extraction of previously selected checkpoints did materialize their stored development predictions and optimizer, without using them for selection.
