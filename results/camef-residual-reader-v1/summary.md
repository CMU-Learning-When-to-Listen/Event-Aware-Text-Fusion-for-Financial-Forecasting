# Residual-exclusive text reader on CAMEF event summaries (exploratory, negative)

Exploratory cohort `CAMEF-C1DS-NEXTRV-v1` restricted to event dates that are trading sessions (train 4,913 events,
validation 1,865; test never opened). Same reader as `results/fed-text-residual-reader-v1` (Stage A only):
`surprise_h = b[type] + g_h(reader(text))`, frozen per-type mean `b`, text branch supervised only by the residual,
zero-initialised head; objectives `res`, `+aux` (tone, neutral share, novelty, tone x novelty from sentence-level
stance probabilities), `+align` (InfoNCE with pre-session price context); frozen vs FOMC-stance-tuned RoBERTa-large
sentence embeddings; every arm also trained with text permuted within event type. 8 arms x 5 seeds, width 32,
epochs 3/6/12 and weight decay by date-blocked 5-fold CV on train.

Heads (the script's `h20`/`h30` labels): head 1 = next-session volatility surprise, head 2 = same-session
volatility surprise (price-only HAR reference, see `results/camef-text-nextrv-v1/summary.md`).
Text: first 800 words of each `full_summary`, 158,442 sentences (60 per event at most), cached in 158 s.
Scripts: `camefresid_cache.py`, `run_fed_text_residual.py --stage a --target-cols premium20,premium30 --ckpts 3,6,12 --d-grid 32`.

## Result (validation; gain = MSE reduction over `b[type]`, average of the two heads; baseline MSE 0.111)

| arm | seeds | gain | 10-date interval | head 1 (next) | head 2 (same) | shuffled gain | real - shuffled | 10-date interval | eff. rank |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|
| `A:frozen/res` | 5 | +0.0000 | [-0.0000, +0.0001] | +0.0000 | +0.0000 | -0.0000 | +0.0001 | [-0.0002, +0.0003] | 2.96 |
| `A:frozen/res+align` | 5 | +0.0000 | [-0.0005, +0.0006] | +0.0001 | -0.0000 | -0.0000 | +0.0000 | [-0.0005, +0.0006] | 7.28 |
| `A:frozen/res+aux` | 5 | +0.0002 | [-0.0007, +0.0011] | +0.0007 | -0.0002 | -0.0002 | +0.0004 | [-0.0005, +0.0013] | 7.88 |
| `A:frozen/res+aux+align` | 5 | +0.0002 | [-0.0005, +0.0009] | +0.0005 | -0.0001 | -0.0003 | +0.0005 | [-0.0003, +0.0012] | 7.13 |
| `A:tuned/res` | 5 | +0.0003 | [-0.0020, +0.0022] | +0.0003 | +0.0003 | +0.0001 | +0.0002 | [-0.0021, +0.0021] | 2.46 |
| `A:tuned/res+align` | 5 | +0.0008 | [-0.0003, +0.0019] | +0.0010 | +0.0007 | -0.0004 | +0.0012 | [+0.0001, +0.0023] | 9.69 |
| `A:tuned/res+aux` | 5 | +0.0002 | [-0.0009, +0.0014] | +0.0008 | -0.0003 | -0.0005 | +0.0007 | [-0.0004, +0.0018] | 4.18 |
| `A:tuned/res+aux+align` | 5 | +0.0004 | [-0.0007, +0.0014] | +0.0010 | -0.0003 | -0.0005 | +0.0008 | [-0.0003, +0.0019] | 5.23 |

## Reading

- All real-text gains are below 0.001 (under 1% of the baseline MSE) and their intervals include zero. No text effect
  is claimed.
- One paired contrast (`A:tuned/res+align`, real minus shuffled, lower bound +0.0001) is nominally above zero. It is one
  of eight arms, its own gain over the baseline includes zero, and its size is 0.1% of the baseline MSE; treat it as noise
  unless it reproduces.
- In training-set cross-validation only `A:tuned/res` was below the baseline (0.0791 vs 0.0798); the other seven arms
  were at or above it.
- With 29 times the Fed training rows and a reader trained to take only the residual, the picture matches
  the Fed cohort and the frozen-embedding ridge test: no detectable text signal in the volatility surprise.
- Limits: Stage A only (frozen or stance-tuned sentence states, no end-to-end LoRA); stance extractor trained on FOMC
  sentences; first 800 words; LLM-generated summaries; events carry only a date; one price series; short epoch grid
  (3/6/12) and width 32 chosen to fit the time budget.
