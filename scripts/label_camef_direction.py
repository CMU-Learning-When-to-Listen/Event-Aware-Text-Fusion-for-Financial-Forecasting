#!/usr/bin/env python3
"""Zero-shot LLM direction and strength labels for CAMEF event summaries (Qwen2.5-7B-Instruct, one A100).

For every event, four multiple-choice questions are asked about the *summary text only* (no date, no event id, no price):
  eq    effect on US stock prices on release day, relative to what investors expected   (A large fall .. E large rise)
  yld   effect on US Treasury yields                                                     (A large fall .. E large rise)
  vol   effect on market volatility (VIX)                                                (A large fall .. E large rise)
  surp  how surprising the news is relative to expectations                              (A not at all .. E extremely)
The answer is not generated: the probabilities of the letters A-E at the first answer position are read from the logits
and turned into an expected score, (index - 2) for eq / yld / vol and index for surp. This gives a continuous score
without sampling noise. Scores are saved with the full probability array for diagnostics.

Caveat (stated in the result note): Qwen2.5 was trained on data that overlaps 2008-2021, so labels may carry memory of
what happened; explanatory-control gains are an upper bound for point-in-time use.
"""

import argparse
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OPTS = {
    "eq": ("How would this news most likely move US stock prices (S&P 500) on the day it is released, relative to what "
           "investors had expected?", ["large fall", "small fall", "no clear effect", "small rise", "large rise"]),
    "yld": ("How would this news most likely move US Treasury yields on the day it is released, relative to what "
            "investors had expected?", ["large fall", "small fall", "no clear effect", "small rise", "large rise"]),
    "vol": ("How would this news most likely move expected stock market volatility (the VIX) on the day it is released, "
            "relative to what investors had expected?", ["large fall", "small fall", "no clear effect", "small rise", "large rise"]),
    "surp": ("How surprising is this news compared with what investors had expected?",
             ["not at all surprising", "slightly surprising", "moderately surprising", "very surprising",
              "extremely surprising"]),
}
KEYS = ("eq", "yld", "vol", "surp")


MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|"
          "Aug|Sep|Sept|Oct|Nov|Dec")


def mask(text):
    """Remove dates and numbers so the model cannot place the event in time or read the data values."""
    text = re.sub(rf"\b({MONTHS})\b\.?(\s+\d{{1,2}}(st|nd|rd|th)?)?(,?\s+(19|20)\d\d)?", "[DATE]", text)
    text = re.sub(r"\b(19|20)\d\d\b", "[YEAR]", text)
    text = re.sub(r"\d[\d,\.]*", "#", text)
    return text


def prompt(tok, text, key, plain=False):
    q, opts = OPTS[key]
    letters = "ABCDE"
    body = (f"Below is a summary of a US economic event or data release.\n\n{text}\n\nQuestion: {q}\n"
            + "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(opts))
            + "\n\nAnswer with a single letter.")
    if plain:  # base model: no chat template, the answer letter follows "Answer:"
        return ("You are a careful financial markets analyst.\n\n" + body + "\nAnswer:")
    msgs = [{"role": "system", "content": "You are a careful financial markets analyst."},
            {"role": "user", "content": body}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", type=int, default=350)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mask", action="store_true", help="remove dates and numbers from the summary before asking")
    ap.add_argument("--plain", action="store_true", help="base model prompt (letters read after 'Answer:')")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    letter_ids = [tok.encode((" " if args.plain else "") + c, add_special_tokens=False)[0] for c in "ABCDE"]
    print("letter ids", letter_ids, flush=True)

    rows = []
    with gzip.open(args.texts, "rt") as f:
        for l in f:
            r = json.loads(l)
            t = " ".join(r["text"].split()[: args.words])
            rows.append((r["event_id"], mask(t) if args.mask else t))
    if args.limit:
        rows = rows[: args.limit]
    items = [(i, k, prompt(tok, t, k, args.plain)) for i, (_, t) in enumerate(rows) for k in KEYS]
    lens = [len(tok(p, add_special_tokens=False).input_ids) for _, _, p in items]
    order = np.argsort(lens)
    probs = np.zeros((len(rows), len(KEYS), 5), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(order), args.batch):
        ix = order[b : b + args.batch]
        enc = tok([items[j][2] for j in ix], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            hidden = model.model(**enc).last_hidden_state[:, -1, :]  # lm_head only at the answer position
            logits = model.lm_head(hidden).float()
        p = torch.softmax(logits[:, letter_ids], dim=-1).cpu().numpy()
        for j, pj in zip(ix, p):
            probs[items[j][0], KEYS.index(items[j][1])] = pj
        if (b // args.batch) % 100 == 0:
            print(f"{b}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    idx = np.arange(5)
    score = np.stack([probs[:, 0] @ (idx - 2), probs[:, 1] @ (idx - 2), probs[:, 2] @ (idx - 2), probs[:, 3] @ idx], 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, event_id=np.array([r[0] for r in rows]), probs=probs, score=score, keys=np.array(KEYS))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
