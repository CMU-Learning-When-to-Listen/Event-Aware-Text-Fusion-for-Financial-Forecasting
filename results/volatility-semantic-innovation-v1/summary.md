# Volatility-semantic innovation v1: repeated-development baseline

The frozen v1 pipeline did not demonstrate the prespecified text benefit. On 142 previously exposed development documents, Local Price, Metadata and Text all produced exactly the same forecasts because both event heads selected zero training passes. The zero Text-versus-Metadata gain and interval follow from that selection; they do not prove that all text lacks useful information. This result is the v1 baseline for the subsequent source-recovery work.

| Forecast | 20/30-minute MAE (bp) | All-six mean pinball (bp) |
|---|---:|---:|
| GlobalInitial | 18.525132 | 5.527249 |
| GlobalPrice | 18.513250 | 5.431510 |
| LocalInitial | 18.525132 | 5.001485 |
| LocalPrice | 18.118385 | 5.002551 |
| Metadata | 18.118385 | 5.002551 |
| Text | 18.118385 | 5.002551 |
| Persistence | 18.525132 | — |
| Full-price training median | 18.508245 | — |
| Event-training weighted median | 18.520596 | — |

Local Price has a descriptive 2.20% lower MAE than Persistence, a 0.407 bp gain with 5-date CI [-0.04783624450596946, 1.0201013448714964] and 10-date CI [-0.04446434912482989, 0.917504500561247]. Local versus Global gains 0.395 bp with respective intervals [-0.14932536337164456, 1.1018199291719126] and [-0.14111637646367003, 1.0368615731795627]. Both comparisons cross zero at both block lengths; these repeatedly examined development results do not establish a reliable price advantage. LocalInitial has the same zero median as Persistence; its interval scores provide the necessary comparison for fixed volatility scaling before learning. In the all-six pinball contrast, Local versus Global gains 0.429 bp with intervals [0.029968722948803442, 1.0613557977812957] and [0.030838685108984302, 1.075260643212695]; Local versus LocalInitial gains -0.001 bp with intervals [-0.05941746862198844, 0.05251551263026807] and [-0.0529840942023438, 0.04967781394862752]. The latter crosses zero and does not isolate a learned risk advantage. Local's observed all-six 80% interval coverage is 69.1%, a descriptive result rather than a proper score. See [metrics](metrics.json) for both block lengths, horizon details and all prespecified comparisons.

Full price training used 205,201 original-training windows; Global and Local transferred the selected 12 and 9 passes. Metadata and Text transferred zero passes. The 142 documents come from a source-defined 149-document subset, with 132 release instants and 119 dates; the same period has been repeatedly exposed. The first preparation attempt failed before predictions and label access because timestamp units differed; the corrected run preserved the frozen models and is documented in [preparation recovery](preparation-recovery.json). No independent confirmation, trading result or causal attribution follows.

The native Text head reduced fit MAE from27.129 to2.568bp over200 passes, while the final56-document selection MAE rose from13.652 to16.907bp. The selected correction was therefore zero. This demonstrates optimization and a fit/generalization gap for this recipe, not that the text contains no information. Both price fits completed60 passes and4260 updates; [native curves](native-selection-curves.png) and [native aggregate](native-aggregate.json) preserve the selection trajectory. The original training records and model artifacts are [cloud-verified](../../docs/updates/2026-12-02-volatility-wandb-cloud-verification.md).
