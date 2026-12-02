#!/usr/bin/env python3
"""Frozen document embeddings of macro release text (GPU box). No labels, no prices.

Reads a JSONL with `series`, `date`, `text`; splits each text into chunks of up to 300 words, mean-pools the last
hidden state of each chunk and averages the chunks. Encoders: frozen RoBERTa-large and FinBERT.
Writes `<out>/embeddings.npz` (series, date, roberta, finbert) - features only, no source text.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def chunks(text, words=300):
    w = text.split()
    return [" ".join(w[i:i + words]) for i in range(0, max(len(w), 1), words)]


@torch.no_grad()
def embed(model_dir, docs, device):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device).eval()
    flat, owner = [], []
    for i, d in enumerate(docs):
        for c in chunks(d):
            flat.append(c)
            owner.append(i)
    owner = np.array(owner)
    vecs = []
    for s in range(0, len(flat), 32):
        enc = tok(flat[s:s + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        vecs.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    vecs = np.concatenate(vecs)
    return np.stack([vecs[owner == i].mean(0) for i in range(len(docs))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--roberta", required=True)
    parser.add_argument("--finbert", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines()]
    rows.sort(key=lambda r: (r["series"], r["date"]))
    texts = [r["text"] for r in rows]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"series": np.array([r["series"] for r in rows]), "date": np.array([r["date"] for r in rows])}
    for name, path in (("roberta", args.roberta), ("finbert", args.finbert)):
        arrays[name] = embed(path, texts, "cuda")
        print(name, arrays[name].shape, flush=True)
    np.savez(out / "embeddings.npz", **arrays)


if __name__ == "__main__":
    main()
