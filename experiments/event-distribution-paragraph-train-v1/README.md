# Event-token training with normalized paragraphs

Status: reviewed source988d87f09f289dfb6959afa3c71aec433971691c; the
[fixed synthetic functional gate passed](../../results/event-semantic-trainability-v1/summary.md),
and [all three real-data H200 fits completed](../../results/event-distribution-paragraph-train-v1/summary.md).
The primary TextStd32-versus-Metadata gain is−0.028369bp with both declared
intervals crossing zero. This is reused inner development, not confirmation. This
finite E02 experiment compares three arms on the same
`FED-PX6TX-ALL-CAL-REL5-DEC-train-PARA170-v1` original-training cohort. All
use the existing `Qwen3-Embedding-0.6B(frozen)+DistributionTransformer128x4(frozen)~EventTokenTail2~BoundedResidualQuantiles`
architecture. Metadata zeros semantic channels; TextNative uses real unit-norm
paragraph embeddings at scale 1; TextStd32 uses those same embeddings multiplied
by 32 immediately before the unchanged model. Slots, masks, source/order/age
features, metadata, initialization and training budget are identical. The
predeclared primary contrast is TextStd32 versus the shared Metadata arm;
TextNative versus Metadata and TextStd32 versus TextNative are secondary.
Report all three arms without choosing a favorable arm. Update zero remains an
eligible price-only candidate.

Scale 32 equals √1024, restoring unit-norm 1024-vector component RMS to about
one; it is supported by input geometry and the earlier pilot's fixed language
scale 32, not chosen from the previously exposed 149-document outcomes. An
unlabeled initialization probe on the 114 fit events found current semantic
delta RMS .009324 versus structural token RMS 1.16907 at scale 1 (.798%);
scale 32 gives .29836 (25.52%). Prior-token ratios are .769% and 24.61%.
These initialization and CPU BF16 final-cast proxy observations do not prove a
performance mechanism or H200 outcome. The [unlabeled source preflight](../../results/event-semantic-scale-preflight-v1/summary.md)
records the source pins and reproducer. Metadata zeros
semantics before projection, so scale 1 and 32 are mathematically equivalent;
the two-step CPU optimizer check confirms identical predictions, gradients and
parameters. Only one Metadata arm runs, not two measured controls.

The original corrected 171-document DEC event pack is subset by ID, excluding
`testimony_quarles20181114a` whose PDF paragraph boundaries are unknown. Its
114-event fit split remains intact; the 57-event inner development split becomes
56. Retain original history, actual time offsets, six targets, 15 metadata
features including original continuous-token length, instant weights, ages and
metadata scaler unchanged. Remap strictly earlier donor indices and reject any
change in donor identity. Original fit/development physical support is disjoint;
a subset preserves that property. Replace only the chunk bank and document offsets
with all 5,359 full builder-normalized paragraph chunks; exclude all 61 prefix
partial chunks. Each paragraph remains ordered, with no truncation. The parent
cache is pinned to original text/source and the corrected Qwen model snapshot.
Recovered normalized paragraphs are not certified PDF layout or release-time
source bytes; `model_text` may omit appendices.

Reuse the immutable joint distribution foundation selected at epoch 9 from its
pre-2016 fitting / 2016–2017 selection chronology, checkpoint SHA
`e10b4b7f4dea5eba6c45d085c7abb65907ad25851bb094930aa417d26f7e99d7`.
All three arms must reproduce original initialization tensor SHA
`a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c`.
The copied final two blocks adapt; the full reference foundation stays immutable.
The original 144,244-window pre-2016 dense replay population is unchanged.

Each arm executes 200 passes / 800 updates, event batch 32, replay batch 2,048,
AdamW with tail LR 1e-4, new-parameter LR 1e-3, weight decay .01, 20-update
warmup, original cosine schedule, gradient clipping 1 and H200 BF16. The event
20/30 and replay six-horizon point MAE plus .25 outer-pinball losses retain equal
weight and original global fit scale. Log epoch objectives, exposure, gradient
norm, clipping and LR; evaluate original 114 fit and 56 inner development every
10 passes plus update zero; select earliest lowest development MAE. Save each
epoch and verify the saved selected model replay and immutable foundation.
The number of updates alone does not demonstrate convergence.

After selecting each arm's checkpoint solely by the fixed median 20/30 MAE,
report secondary distributional diagnostics against the same immutable price
foundation on the same inner-development documents: proper pinball loss for
each quantile .1/.5/.9 and their mean, averaged over 20/30 minutes and
separately over all six horizons,
plus empirical 80% interval coverage and mean interval width for those horizon
groups. Use the same release-instant weights and report each arm and the price
reference. Save the selected quantiles and the initial immutable-price quantiles
from the existing forward evaluations; confirm the zero-correction distribution
equals the reference. Paired 5/10-date exploratory intervals may be reported
consistently in the analysis. Coverage alone is not evidence of a successful
forecast, and distribution metrics do not select checkpoints, alter the primary
TextStd32 versus Metadata signed-MAE contrast, or replace a failed MAE outcome.

Source, inputs, data/audit SHA, checkpoint and tensor fingerprints are required.
Offline W&B uses SDK 0.28.1, canonical project `gs-fuse-research-reset`, fixed
8-character run IDs `ep170met`, `ep170tn1` and `ep170ts2` for Metadata,
TextNative and TextStd32 respectively, and display names containing
this campaign and arm. Restore Torch CPU/CUDA RNG after W&B initialization.
No 149-document development or original test labels are accessed. This is an
exploratory repeatedly exposed 56-document training-era selection, not an
independent test. Comparison with the earlier 171-document continuous-chunk
experiment changes both cohort membership and text segmentation; it cannot
identify an isolated paragraph effect.

Preparation interface (all source files are fixed by SHA in the script):

```
python -m scripts.prepare_event_distribution_paragraph \
  --original-pack ORIGINAL_PREPARED_NPZ --original-audit ORIGINAL_PREPARED_JSON \
  --paragraph-pack PARAGRAPH_TRAIN_NPZ --paragraph-audit PARAGRAPH_AGGREGATE_JSON \
  --out NEW_INPUT_DIRECTORY
```

Each reviewed one-H200 training run uses a distinct empty output directory and
pins the prepared NPZ and audit SHA externally:

```
python -m scripts.run_event_distribution_paragraph \
  --event-pack PREPARED_NPZ --event-audit PREPARED_JSON \
  --event-pack-sha256 PREPARED_SHA --event-audit-sha256 AUDIT_SHA \
  --foundation JOINT_EPOCH_LAST --foundation-status JOINT_STATUS \
  --foundation-sha256 e10b4b7f4dea5eba6c45d085c7abb65907ad25851bb094930aa417d26f7e99d7 \
  --cache ORIGINAL_DENSE_CACHE --out NEW_ARM_DIRECTORY --code-commit COMMIT \
  --arm Metadata --semantic-input-scale 1 --budget-seconds 3000
```

Repeat in separate outputs with `--arm Text --semantic-input-scale 1` for
TextNative and `--arm Text --semantic-input-scale 32` for TextStd32. These are
the only three allowed arm/scale combinations; no scale grid is authorized.
Respect the two-H200 concurrency
limit. A bounded failure or out-of-memory is reported honestly; no automatic
batch-size change or paragraph truncation is authorized. The real input preflight
found 245 maximum current paragraphs, so padded attention memory and runtime
require particular attention during the first execution.
