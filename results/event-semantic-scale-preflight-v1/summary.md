# Initial semantic-token scale: unlabeled preflight

At the original joint event model's initialization, unit-norm paragraph vectors produce a small semantic contribution compared with the structural terms added to each text token. This is an **initialization-only, descriptive calculation**, not evidence of predictive value, a failure mechanism, convergence, or the behavior of the trained model.

On the original 114 fit events, the 2,992 current paragraphs have the following coordinate RMS. Each projection contribution uses the stored initial weights; the semantic difference is `projection(scale × vector) − projection(0)`. Structural terms are measured separately and need not add in quadrature.

| Component | RMS |
| --- | ---: |
| Projection bias | 0.14396 |
| Current-source embedding | 1.01994 |
| Order projection | 0.43302 |
| Age projection | 0.37130 |
| Sum with zero semantic input | 1.16907 |
| Semantic difference, scale 1 | 0.009324 |
| Semantic difference, scale 32 | 0.29836 |

The semantic difference is respectively 0.798% and 25.52% of the zero-semantic token RMS. Mean semantic vector L2 norms are 0.1040 and 3.3287. The inputs have unit L2 norm; 32 is √1024. For the 93 fit receivers with an available paragraph donor (2,382 prior paragraphs), the corresponding ratios are 0.769% and 24.61%.

As a limited numerical proxy, FP32 full token sums for real and zero semantic inputs were independently cast to BF16 and compared coordinate by coordinate. For current paragraphs 21.02% of coordinates at scale 1 and 0.72% at scale 32 had equal rounded values; no complete token was identical across all 128 coordinates. This is a **CPU final-cast comparison**, not a reproduction of H200 autocast, intermediate rounding, attention, gradients, or training. The prior-token fractions are 21.71% and 0.74%.

## Method and reproducibility

The calculations use the pinned original joint initial state, original event-pack fit IDs, age and donor metadata, and the pinned full-paragraph bank. Current and prior tokens use the architecture's source embedding, separate order projection and `log1p(hours)` age projection. Only full paragraph vectors are analyzed; prefix-partial vectors are excluded. No market returns, target fields, 149-document development outcomes, or model fitting are used. Whole-file hashing reads opaque source bytes; compressed arrays may be materialized before selecting fit rows.

[Aggregate](aggregate.json) and [provenance](provenance.json) give measurements, input hashes and source fingerprints. The source model is [event_distribution_fusion.py](../../model/event_distribution_fusion.py); the saved checkpoint's recorded initial tensor fingerprint is `a41ad2d5e976a319cb8c59c5e5c22e3df899bffb89a9589f65eae6e68b12e72c`. The source checkpoint file itself is pinned separately in provenance.

To rerun with authorized local private inputs in the documented directory structure:

```sh
python results/event-semantic-scale-preflight-v1/reproduce.py \
  --private-root "$PRIVATE_INPUT_ROOT" --out /tmp/event-semantic-scale.json
```

The reproducer verifies the exact source-file SHA-256 values before computation; the private inputs and learned state are not included in this public package. A local CPU replay reproduced the aggregate exactly using PyTorch 2.5.1. Different library or CPU implementations may produce small floating-point differences.
