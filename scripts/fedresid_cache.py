#!/usr/bin/env python3
"""Cache sentence-level states of the Fed text cohort for the residual text reader (GPU box).

Depends on `score_fed_text_stance.py` (same directory) for the sentence splitter, the hash-checked
loader (train/val only, two incomplete statements dropped) and the stance fine-tuning routine.
Writes, per sentence: frozen RoBERTa-large embedding, stance-tuned RoBERTa-large embedding and stance
probabilities (dovish, hawkish, neutral); plus the tuned weights for the end-to-end arms.
No price label is read. Source text is not written.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_fed_text_stance as base  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fomc-dir", required=True)
    parser.add_argument("--fed-dir", required=True)
    parser.add_argument("--roberta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=2, help="stance fine-tuning seed (chosen by FOMC dev macro-F1 in the earlier run)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, t0 = "cuda", time.time()

    docs = sorted(base.load_fed(args.fed_dir), key=lambda d: d["event_id"])
    doc_sents = [base.sentences_of(d["text"]) for d in docs]
    flat = [s for ss in doc_sents for s in ss]
    owner = np.repeat(np.arange(len(docs)), [len(ss) for ss in doc_sents])
    print(f"{len(docs)} documents, {len(flat)} sentences", flush=True)

    tok = AutoTokenizer.from_pretrained(args.roberta)
    frozen = AutoModelForSequenceClassification.from_pretrained(args.roberta, num_labels=3, ignore_mismatched_sizes=True).to(device).eval()
    _, e_frozen = base.score(frozen, tok, flat, device, "embedding")
    del frozen
    torch.cuda.empty_cache()

    train = pd.read_csv(Path(args.fomc_dir) / "train.csv")
    model, tok, dev_f1 = base.fine_tune(args.roberta, train, args.seed, device)
    probs, e_tuned = base.score(model, tok, flat, device, "classifier")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / f"tuned_roberta_seed{args.seed}.pt")
    np.savez(out / "sentence_states.npz", frozen=e_frozen.astype(np.float16), tuned=e_tuned.astype(np.float16),
             probs=probs.astype(np.float32), owner=owner, event_id=np.array([d["event_id"] for d in docs]),
             split=np.array([d["split"] for d in docs]), event_type=np.array([d["event_type"] for d in docs]))
    info = {"documents": len(docs), "sentences": len(flat), "stance_seed": args.seed, "fomc_dev_macro_f1": dev_f1,
            "label_order": "0 dovish, 1 hawkish, 2 neutral", "test_rows_read": 0,
            "score_script_sha256": hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
            "seconds": time.time() - t0}
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
