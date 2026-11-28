# Complete token coverage for a frozen embedding reference

Owner Nicole. Run `fed-qwen-coverage-v1`, preparation November27,2026.
This is a feature extraction job, not evidence of forecasting improvement.

Model Qwen/Qwen3-Embedding-0.6B at revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Ten official files totaling
1,207,487,354 bytes were staged; sizes and LFS SHA256 or Git blob hashes checked against
the pinned Hugging Face API manifest. [Official usage](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

Inputs are the existing verified-text JSONLs for `FED-PXTX-ALL-REL5-v2`, with the two
previously excluded incomplete training texts still excluded:171 train/149 validation.
No test file is opened. Saved text often lacks recoverable paragraph structure, so the
new representation uses continuous nonoverlapping1024-token chunks with full coverage,
ordered by source token position; these are explicitly not original paragraphs.

Run offline using AutoTokenizer/AutoModel with left padding, last-nonpadding-token
pooling and float32 L2 normalization; BF16 inference, batch8, one H200. Preserve individual
chunk vectors, offsets and counts. Separately encode each document's first2048 Qwen tokens.
Those prefixes are not token-for-token equivalent to a Llama tokenizer's2048-token prefix.
All private vectors stay off public Git. Publish only aggregate counts/checksums.

Three CPU checks cover exact chunk reconstruction, tails/boundaries and padded pooling.
The extractor asserts zero missing tokens and finite output. Modern pretrained weights may
contain later historical knowledge; exact input timestamps do not remove that limitation.
Neither an encoder probe nor full text coverage establishes predictive financial value.
