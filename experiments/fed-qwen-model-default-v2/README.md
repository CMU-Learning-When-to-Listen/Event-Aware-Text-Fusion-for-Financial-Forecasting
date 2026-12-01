# Training-only paired framing recovery

The prepared comparison runs `raw-content-v1` and `model-default-v2` sequentially
on the same H200 and software environment using the existing pinned ten-file
model snapshot and `train-cache.json`. It uses all 171 retained training texts,
1024-content-token chunks, batch8 and BF16. Only framing changes. No validation
or test text, market outcomes, or model-selection scores are opened.

Use `python -m scripts.run_qwen_train_framing --model-dir ... --text-dir ...
--manifest experiments/fed-qwen-model-default-v2/train-cache.json --out ...
--code-commit <40-character-source> --run-id fed-qwen-framing-train-h200-v2`.
The model directory must contain exactly the pinned files; make a private
hard-linked view if the existing download also contains cache bookkeeping.
The fresh output directory records each phase, both cache hashes, complete
token accounting, paired vector drift and nearest-neighbor agreement.

The process budget is 3000 seconds, within a one-GPU 55-minute scheduler job.
The scheduler owns execution after submission; a lost local browser or SSH
connection cannot stop its next phase. W&B runs in explicit offline mode and
records private cache artifacts locally for later authenticated synchronization.
Offline records are **not** confirmed uploads to the W&B service. Model weights,
texts, vectors, account details and scheduler paths stay off public GitHub.

Successful cache extraction or vector drift does not establish semantic quality,
price predictability or completion of D02's downstream comparison. Preserve the
older cache. Further reader selection must remain within original training
dates under `docs/FINAL_MODEL_SELECTION_CONTRACT.md`; do not run the historical
pilot's validation/refit stage without a separately frozen protocol.
