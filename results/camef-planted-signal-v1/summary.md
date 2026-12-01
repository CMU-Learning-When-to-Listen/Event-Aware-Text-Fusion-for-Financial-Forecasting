# Planted-signal recovery test of the residual text reader and of ridge (CAMEF, exploratory)

Question: the reader found nothing on `CAMEF-C1DS-NEXTRV-v1` (`results/camef-residual-reader-v1`). Could it have found a
signal of a given size? A known text signal is added to the two targets (next- and same-session volatility surprise) and
the same pipeline is run on train (fit, CV) and validation (scored once; test never read).

Plant (`scripts/plant_text_signal.py`): `y' = y + c * s(text)`, `s` = random unit direction in the whitened top-32
principal components of the document-mean frozen RoBERTa-large sentence embedding (fitted on train), different direction per
head; `c` such that the plant explains a fraction f of the new within-type residual variance. Ceiling = f x validation baseline
MSE (0.111-0.117); a gain equal to the ceiling would mean the signal is recovered exactly. Three plantings (directions) per
f; one planting at f = 0 (control, no signal). Reader: Stage A, 5 seeds, width 32, epochs 3/6/12 and weight decay by
date-blocked CV on train (`--a-arms` selects arms). Ridge: PCA-64 scores of the same document vectors, alpha by CV.
Detection = lower end of the 10-date block-bootstrap interval of the validation gain above zero.

## Result (detections out of 3 plantings; mean gain as a share of the ceiling in brackets)

| f (plant share of residual variance) | ceiling (MSE) | ridge PCA-64 | `A:frozen/res` | `A:frozen/res+aux` | `A:frozen/res+aux+align` | `A:tuned/res+aux+align` |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (control, 1 planting) | 0 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| 1% | 0.0013 | 0/3 (0.10) | 1/3 (0.33) | 0/3 (0.38) | 0/3 (0.05) | 0/3 (0.31) |
| 2% | 0.0026 | 1/3 (0.52) | **3/3** (0.41) | 1/3 (0.30) | 0/3 (0.11) | 0/3 (0.17) |
| 5% | 0.0069 | 3/3 (0.74) | 3/3 (0.41) | 1/3 (0.31) | 1/3 (0.18) | 2/3 (0.25) |

Per-planting numbers: `aggregate_res_and_align_arms.json`, `aggregate_res_aux.json`.

## Reading

- The plain residual reader `res` is the most sensitive reader arm: it finds a 2% plant 3 of 3 times and a 1% plant once. It
  recovers about 40% of the ceiling. On CAMEF it returned `+0.0000 [-0.0000, +0.0001]` (`results/camef-residual-reader-v1`),
  so CAMEF has no 2% (and likely no 1-2%) signal that is linear in the frozen sentence-mean embedding.
- The extra objectives cost sensitivity. `res+aux+align` (the pre-registered primary arms in `fed-text-residual-reader-v1`,
  frozen and tuned encoder) missed all three 2% plants and found a 5% plant in only 1-2 of 3. Their null results on Fed and
  CAMEF therefore constrain a text effect less than the null of the plain `res` arm does. The `res+aux` arm, which gave the
  Fed lead, is in between (2% found 1/3).
- Ridge with PCA-64 is the most efficient at 5% but needs about as much signal as the plain reader at 2% (1/3 vs 3/3).
- The control planting (f = 0) produced no detection in any arm (one planting only: no false-positive rate is estimated).
- Limits: the plant is linear in the exact vector the frozen arms read, so recovery rates are an upper bound for real text;
  tuned-encoder arms read a different embedding than the one the plant lives in; three plantings per level; CAMEF-sized data
  (4,913 train events, 1,865 validation, 5 seeds); Stage B (LoRA) not tested; no claim about Fed (171 train events), where
  the power analysis (`results/text-signal-power-v1`) already says a 5% signal is needed.
- Consequence for the re-test: `docs/experiments/TEXT_SIGNAL_RETEST_PREREG.md` (draft) now uses `A:frozen/res` as the reader
  primary arm and keeps `res+aux` / `res+aux+align` as ablations.
