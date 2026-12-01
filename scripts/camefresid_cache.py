#!/usr/bin/env python3
"""Cache sentence-level states of CAMEF event summaries for the residual text reader (GPU box).

Same outputs as `fedresid_cache.py` (frozen RoBERTa-large embedding, stance-tuned embedding, stance probabilities per
sentence; documents sorted by event_id) so that `run_fed_text_residual.py --stage a` can read them. The stance-tuned
weights come from `fedresid_cache.py` (RoBERTa-large fine-tuned on public FOMC sentences, no price label).
Only events listed in `targets.csv` (train/validation) are read; sentences per event are capped.
"""

import argparse
import gzip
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
    parser.add_argument("--texts", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--roberta", required=True)
    parser.add_argument("--tuned-weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-sentences", type=int, default=60)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device, t0 = "cuda", time.time()

    keep = set(pd.read_csv(args.targets).event_id.astype(str))
    docs = sorted(({"event_id": r["event_id"], "split": r["split"], "text": r["text"]}
                   for r in map(json.loads, gzip.open(args.texts, "rt", encoding="utf-8")) if r["event_id"] in keep),
                  key=lambda d: d["event_id"])
    if len(docs) != len(keep):
        raise ValueError("Texts and targets disagree")
    doc_sents = [base.sentences_of(d["text"])[: args.max_sentences] or [d["text"][:500]] for d in docs]
    flat = [s for ss in doc_sents for s in ss]
    owner = np.repeat(np.arange(len(docs)), [len(ss) for ss in doc_sents])
    print(f"{len(docs)} documents, {len(flat)} sentences", flush=True)

    tok = AutoTokenizer.from_pretrained(args.roberta)
    model = AutoModelForSequenceClassification.from_pretrained(args.roberta, num_labels=3, ignore_mismatched_sizes=True).to(device).eval()
    _, e_frozen = base.score(model, tok, flat, device, "embedding", batch=128)
    print(f"frozen done {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(torch.load(args.tuned_weights, map_location="cpu"))
    model.to(device).eval()
    probs, e_tuned = base.score(model, tok, flat, device, "classifier", batch=128)
    print(f"tuned done {time.time() - t0:.0f}s", flush=True)
    np.savez(out / "sentence_states.npz", frozen=e_frozen.astype(np.float16), tuned=e_tuned.astype(np.float16),
             probs=probs.astype(np.float32), owner=owner, event_id=np.array([d["event_id"] for d in docs]),
             split=np.array([d["split"] for d in docs]))
    (out / "info.json").write_text(json.dumps({"documents": len(docs), "sentences": len(flat), "max_sentences": args.max_sentences,
                                               "test_rows_read": 0, "seconds": time.time() - t0}, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
