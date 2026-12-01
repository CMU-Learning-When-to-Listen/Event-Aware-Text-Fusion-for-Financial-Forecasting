# Real-unit-vector synthetic learnability preflight

**Status: prepared; no GPU run yet.** This bounded functional check asks whether the existing `JointEarlyFusion` can fit a deliberately simple synthetic distinction at its native semantic scale and at a fixed 32× semantic scale. It selects and evaluates only original-training fit inputs and frozen Qwen paragraph vectors. It is not a financial forecasting experiment, model selection, test of semantic understanding, or diagnosis of why a real-data result failed.

## Data and frozen construction

Pin the original event pack, audit, native fit manifest, original joint `initial-state.pt` and full paragraph cache by the entrypoint constants. Hashing input files reads their opaque bytes. NPZ loading materializes the original-training input fields (`history`, `minutes`, `metadata`, `current_age` and event IDs) for all 171 rows, including unused inner-development rows, and the complete 170-document paragraph bank including 61 prefix partials. It does not materialize market returns/targets or development-index arrays, and does not open original validation/test inputs. Selection, gradients and evaluation use only 16 fit rows and vectors from the 114 fit documents; non-fit and prefix-partial vectors are excluded from vector choice. The completed original joint initial tensor digest is checked on every arm.

Take the first 16 rows of the fixed 114-event fit index, duplicate each into a pair, and keep each pair's price history, time offsets, metadata, current-token mask and age identical. Use one current paragraph token and no past tokens. The first vector is the first full paragraph of the first fit document; the second is the other fit paragraph with lowest cosine similarity to it, with deterministic first-index tie-breaking. Require unit-normalized vectors and a distinct pair. Both vector indices, float32 byte hashes and cosine are recorded privately; all 61 prefix-partial vectors and all non-fit documents are excluded from vector selection.

At the frozen price foundation, compute median and lower/upper widths in evaluation mode. For each of six horizons set `delta = min(2 bp, 0.25 × mean(lower_width, upper_width))`; reject nonfinite, nonpositive or numerically tiny deltas. The two synthetic labels for each pair are `base_median − delta` and `base_median + delta`. Every label is generated from the frozen foundation, with no market target. Since the head correction is bounded by the detached positive width scale, these labels are within its nominal range.

## Fixed three-arm procedure

- **Metadata:** scale 1, semantics zeroed by the existing `metadata_only` path; metadata and token layout remain matched.
- **TextNative:** the two original unit vectors at scale 1.
- **TextStd32:** those same vectors at scale 32.

Each arm restarts from the exact same joint initial state, uses the unchanged model implementation, the original tail/new AdamW parameter groups, learning rates, warmup/cosine schedule horizon, weight decay and gradient clipping. FP32 parameters and CUDA BF16 autocast are used on one H200. Dropout RNG is reset identically after construction. Use equal weights, one full batch of 32, original 20/30 event objective including the quantile term, **no dense replay**, and exactly 800 updates per arm unless the bounded wall watchdog interrupts. Deterministic evaluation occurs at update 0 and every 25 updates, with normalized MAE `mean(|prediction−synthetic_target| / delta)` over both 20- and 30-minute horizons; trace also retains the most recent training loss and pre-clip gradient norm. No synthetic model checkpoint is written or used to initialize real training.

For two identical metadata-only inputs with opposing symmetric labels, the triangle inequality gives normalized MAE at least 1 per pair/horizon. The predeclared functional gate passes only if every Metadata evaluation is at least `0.9999` and the best TextStd32 evaluation is at most `0.25`. TextNative is reported under the identical budget. Failure means inspect implementation/representation before treating the planned semantic training as valid; do not change the vector rule, gate or budget after seeing this result. Passing establishes learnability of this artificial signal, not useful semantics or a cause of any market outcome. All fixed real-data arms remain separate decisions.

## Review and execution

After source review and commit, run on Nicole's personal GPU resource with a **new** output directory:

```sh
python scripts/probe_event_semantic_trainability.py --event-pack "$EVENT_PACK" --event-audit "$EVENT_AUDIT" --paragraph-cache "$PARAGRAPH_CACHE" --manifest "$NATIVE_MANIFEST" --initial "$ORIGINAL_JOINT_INITIAL" --out "$NEW_OUT" --code-commit "$COMMIT" --wall-seconds 900
```

`status.json` distinguishes complete, failed and wall-limit-incomplete; only complete runs contain all three full traces. Inspect `functional_gate_pass` separately from process completion. Private config records the vector fingerprints and input provenance; publish only aggregates and limitations. Local non-GPU checks: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_event_semantic_trainability.py`.
