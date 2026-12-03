# Train-only readers on the selected DEC price reference

Status: completed; see the [verified result](../../results/fed-dec-reader-train-v1/summary.md). Owner: Nicole. Run ID: `fed-dec-reader-train-v1`.

## Question and fixed comparison

Does actual document content improve original-training-period development MAE beyond the selected dense-price representation and event metadata? Use the completed original60-epoch price trajectory's **best_model at epoch25**, not its final model. The source checkpoint SHA-256 is `3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a`; its dense-price input manifest is `5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4`. Fit ends before2016, selection before2018. The final checkpoint was selected using only2016–2017.

The five fixed arms are PriceOnly, MLP-Metadata, MLP-Text, Attn-Metadata and Attn-Text. Keep existing reader shapes, initial weights, full-pass updates, optimizer, stopping rules and weighted20/30-minute return-MAE objective. The two text arms must outperform their separately trained same-shape metadata partners to support incremental text value. Include update0. No new hyperparameter search or top-block unfreezing is introduced.

The text cache is the corrected `model-default-v2` Qwen3-Embedding-0.6B cache: same171 training documents,579 contiguous nonoverlapping content-token chunks,1024 maximum content tokens/chunk and no omitted tokens. These are **token chunks, not guaranteed linguistic paragraphs**. Attention receives chunk order/availability/age; the MLP uses the existing token-weighted chunk pooling. Cache train NPZ SHA-256: `a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4`. Training JSONL SHA-256: `7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760`.

## Fresh matched event inputs

The DEC event cache is rebuilt from the frozen alignment and source prices. Every event must match the historical audited EMB training reference in ID/order, origin, text cutoff and20/30 targets within1e-11bp. It uses the same strict-calendar union support, but DEC includes the final bar available at the decision. Do not reuse EMB histories or hidden states. Reject missing support or mismatches instead of silently changing the cohort. Preserve the source bar-label convention limitation.

Fitting uses114 original-training documents before2018; inner development uses57 later original-training documents, with all physical support purged across the boundary. These are not original validation or independent confirmation. Raw source bytes are hashed and timestamps scanned, but numeric OHLC conversion stops at the last required training target. No original validation/test text, cached arrays or outcomes are opened.

## Execution and acceptance

Use `scripts/build_fed_dec_train_cache.py`, then audit the explicit `--backbone-clock decision --dec-manifest ... --selection-only` path in `scripts/run_fed_joint_reader_pilot.py`. Verify its audit and source/cache hashes before passing that exact audit hash to training. Reader work is CPU FP32 on Nicole's personal GPU resource's CPU queue; no additional GPU allocation is needed for this small frozen-state comparison.

Record selected and completed updates, fitting/development curves, separately trained metadata comparisons and frozen-price baseline. Preserve selected private weights and paired per-event development predictions so metrics can be independently checked. A zero-step optimum remains a failed nonzero-adaptation test, not evidence that language has no information. Later exposed-period selection and few independent release dates limit inference.

This changes both the price checkpoint and clock relative to the historical inherited-reader experiment: that historical comparison is a **package comparison**, not a causal effect of either change. Within this run, the price representation, cohort and endpoints remain fixed across arms. No final refit, independent test or new language intervention is authorized by this protocol alone; use the existing evidence gates and project authorization.
