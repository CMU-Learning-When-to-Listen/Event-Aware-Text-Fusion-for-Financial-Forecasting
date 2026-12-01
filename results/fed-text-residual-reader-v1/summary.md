# Residual-exclusive text reader for the post-release volatility surprise (negative result)

Cohort `FED-PXTX-ALL-REL5-v2` (train 171 after the two incomplete statements, validation 149; hashes of the
text files checked; `test.jsonl` never opened). Script `scripts/run_fed_text_residual.py` (+
`build_fed_text_residual_targets.py`, `fedresid_cache.py`), one A100, 3.58 h, finished normally.

## Model change

`premium_h = b_h[type] + g_h(reader(text))`, h = 20, 30 min. `b_h[type]` is the frozen per-type training mean of the
premium (premium = log RV minus the ordinary-day model forecast). The text branch `g_h` has a zero-initialised head and
is supervised only by the residual `premium_h - b_h[type]` (REST-TS-style residual-exclusive supervision).
Loss = residual + aux (text-internal labels only: tone, neutral share, novelty, tone x novelty) + align
(InfoNCE between the text vector and the pre-release price context, after M2VN). Every arm is also trained with text
permuted within event type; that control has the same selection protocol.

- Stage A: frozen or stance-tuned RoBERTa-large sentence embeddings + small attention-pooling reader; 8 arms,
  20 seeds, hyper-parameters and epochs by date-blocked 5-fold CV on train.
- Stage B: stance-tuned RoBERTa-large + LoRA trained end to end; 3 arms, 40 seeds, early stopping on a date-blocked
  hold-out of train (epoch 0 = baseline).
- Pre-registered primary arms: `A:tuned/res+aux+align`, `B:res+aux+align`. A text effect is claimed only if the
  ensemble gain over `b_h[type]` has a 10-date interval above zero and beats its pair-broken control.

## Result (validation, mean squared error gain over `b_h[type]`; baseline validation MSE 0.373)

| arm | seeds | gain | 10-date interval | shuffled gain | real - shuffled | 10-date interval | delta | eff. rank |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `A:frozen/res` | 20 | +0.0065 | [-0.0057, +0.0178] | +0.0020 | +0.0045 | [-0.0074, +0.0154] | 0.087 | 1.79 |
| `A:frozen/res+align` | 20 | +0.0007 | [-0.0004, +0.0018] | +0.0001 | +0.0006 | [-0.0006, +0.0018] | 0.009 | 2.60 |
| `A:frozen/res+aux` | 20 | +0.0085 | [+0.0002, +0.0174] | +0.0014 | +0.0072 | [+0.0000, +0.0146] | 0.064 | 2.73 |
| `A:frozen/res+aux+align` | 20 | +0.0075 | [-0.0006, +0.0162] | -0.0009 | +0.0084 | [+0.0005, +0.0172] | 0.063 | 3.08 |
| `A:tuned/res` | 20 | +0.0019 | [-0.0262, +0.0275] | -0.0009 | +0.0028 | [-0.0265, +0.0293] | 0.202 | 2.32 |
| `A:tuned/res+align` | 20 | +0.0006 | [-0.0054, +0.0070] | -0.0002 | +0.0008 | [-0.0051, +0.0073] | 0.056 | 2.65 |
| `A:tuned/res+aux` | 20 | +0.0024 | [-0.0319, +0.0345] | +0.0017 | +0.0007 | [-0.0310, +0.0288] | 0.229 | 3.55 |
| **`A:tuned/res+aux+align`** (primary) | 20 | +0.0012 | [-0.0060, +0.0084] | -0.0001 | +0.0013 | [-0.0044, +0.0071] | 0.054 | 2.50 |
| `B:res` | 40 | +0.0046 | [-0.0041, +0.0131] | +0.0024 | +0.0023 | [-0.0058, +0.0100] | 0.066 | 4.83 |
| `B:res+aux` | 40 | +0.0014 | [-0.0033, +0.0061] | +0.0006 | +0.0008 | [-0.0035, +0.0054] | 0.037 | 5.16 |
| **`B:res+aux+align`** (primary) | 40 | +0.0011 | [-0.0041, +0.0063] | +0.0005 | +0.0007 | [-0.0038, +0.0053] | 0.042 | 5.44 |

Stage B: the early-stopping rule chose epoch 0 (no text) in 42-45% of the seeds; per-seed gains average about zero
(`B:res` -0.0051 +- 0.0149).

## Reading

- Both pre-registered primary arms have intervals that include zero and do not beat their controls: no text effect is
  claimed.
- Three of the eleven arms (`A:frozen/res+aux`, `A:frozen/res+aux+align`, paired) have a lower bound at or just above
  zero. They are ablations, one comparison among eleven, with gains of at most 0.0085 (about 2% of the baseline MSE);
  treat them as a lead to re-test on new releases, not as a result.
- In training-set cross-validation (`cv_stage_a.json`) no Stage A arm beats the baseline.
- Diagnostics: effective rank of the pooled text vectors is 1.8-5.4 (Stage A 1.8-3.6), the prediction divergence delta
  is small (0.01-0.23 sd of the residual), and the auxiliary and alignment gradients are 10-100 times the residual
  gradient. The text branch carries little target-relevant information; with 171 training rows this reads as weak signal
  and small sample, not as a bug that more regularisation would fix.
- Limits: LoRA/encoder was trained on public FOMC sentences, applied to speeches (76 of 149 validation releases but
  46 of 171 training releases); aux labels come from the same encoder family; one stance fine-tuning seed (2) was used;
  the residual reader was not tried on the signed return; GS-Fuse itself was not changed in this run.

## Lead to re-test on new data (not a finding)

Two Stage A arms had a lower bound at or just above zero in the table above: `A:frozen/res+aux` (gain +0.0085, interval
[+0.0002, +0.0174]) and `A:frozen/res+aux+align` (real minus shuffled, interval [+0.0005, +0.0172]). Neither was
pre-registered as primary, they are two of eleven arms with no multiplicity correction, the gains are about 2% of the
baseline MSE, and no arm beat the baseline in training-set cross-validation. **Status: pending re-test on new data.**
Not to be cited as evidence that text helps.

Re-test rule (fixed now, before any new data is read): arm `A:frozen/res+aux` with the Stage A width, weight decay and
epoch count chosen by the same date-blocked CV on the new training rows; new releases that were in neither the Fed
cohort `FED-PXTX-ALL-REL5-v2` nor the CAMEF cohort (for example the macro text from PR #51 once it exists, or later
Fed releases); a text effect counts only if the 10-date interval of the gain over the per-type baseline is above zero
and the same arm beats its text-permuted control with a paired interval above zero.
