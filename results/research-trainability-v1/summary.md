# Training-path diagnostic: three declared fit tolerances passed

Completed on Nicole's personal GPU resource using source commit `372dd925074ef2ef6301bb006c30c7074bee1a9f`. These are debugging cases with FP32, no dropout or weight decay, AdamW at initial learning rate 0.001, and MSE; they intentionally differ from the production recipe.

| Case | Updates | Training MSE / zero predictor MSE | Declared tolerance |
|---|---:|---:|---:|
| 64 original training windows | 700 | 0.0007988691862994386 | 0.001 |
| Known synthetic price signal | 250 | 0.007958837010497032 | 0.01 |
| Four-case price × text interaction | 200 | 0.000002414982645859709 | 0.001 |

The synthetic fresh-input probe has MSE / zero MSE **0.01048126**. The interaction training MSE is **2.414982645859709e-6**, below the additive-function floor of 1 for this balanced four-case construction. This is a finite synthetic diagnostic, not a market experiment.

![Aggregate diagnostic training curves](training-curves.png)

The checks show these debug configurations can fit a small original training subset and known signal/interaction paths. They do **not** establish convergence of the original full-size production recipe, market generalization, or market gain. No market validation or test was scored. Some interaction parameters have zero first-backward gradient in the recorded initialization; passing the fit criterion does not establish every parameter had a nonzero initial gradient.

[Original numeric metrics](metrics.json) retain their recorded values. [Provenance](provenance.json) records source, tensor and checkpoint hashes; weights and per-window predictions remain private. [Plot script](plot.py) contains only recorded aggregate curves. The collected source verification reports ten matching SHA256 files. No upload or registry update is represented here.
