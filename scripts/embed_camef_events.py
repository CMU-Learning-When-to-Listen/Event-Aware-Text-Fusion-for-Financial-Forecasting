#!/usr/bin/env python3
"""Frozen document embeddings of CAMEF event summaries (GPU box). No price label is read.

  roberta  frozen RoBERTa-large, mean over the first `--chunks` 510-token chunks, then mean-pooled tokens
  qwen     frozen Qwen2.5-7B, mean-pooled last hidden state over the first `--qwen-tokens` tokens (bf16)
Output: embeddings.npz (event_id order of the input, float16) + info.json.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def load(path):
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]
    return [r["event_id"] for r in rows], [r["text"] for r in rows], [r.get("n_words", len(r["text"].split())) for r in rows]


@torch.no_grad()
def roberta(texts, model_dir, chunks, device, batch=32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
    pieces, owner = [], []
    for i, text in enumerate(texts):
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        for s in range(0, min(len(ids), 510 * chunks), 510) or [0]:
            pieces.append(ids[s:s + 510])
            owner.append(i)
    owner = np.array(owner)
    order = np.argsort([len(p) for p in pieces])
    out = np.zeros((len(pieces), 1024), dtype=np.float32)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok.pad({"input_ids": [[tok.cls_token_id] + pieces[j] + [tok.sep_token_id] for j in idx]}, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    return np.stack([out[owner == i].mean(0) for i in range(len(texts))])


@torch.no_grad()
def qwen(texts, model_dir, tokens, device, batch=8):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=tokens, padding=True, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--roberta", required=True)
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--qwen-tokens", type=int, default=1024)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids, texts, n_words = load(args.texts)
    t0 = time.time()
    print(f"{len(ids)} events", flush=True)
    r = roberta(texts, args.roberta, args.chunks, "cuda")
    print(f"roberta done {time.time() - t0:.0f}s", flush=True)
    torch.cuda.empty_cache()
    q = qwen(texts, args.qwen, args.qwen_tokens, "cuda")
    print(f"qwen done {time.time() - t0:.0f}s", flush=True)
    words = np.array(n_words)  # original length; the text itself may be truncated before packing
    np.savez(out / "embeddings.npz", event_id=np.array(ids), roberta=r.astype(np.float16), qwen=q.astype(np.float16), words=words)
    (out / "info.json").write_text(json.dumps({"events": len(ids), "chunks": args.chunks, "qwen_tokens": args.qwen_tokens,
                                               "seconds": time.time() - t0}, indent=2) + "\n")


if __name__ == "__main__":
    main()
