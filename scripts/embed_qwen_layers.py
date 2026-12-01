#!/usr/bin/env python3
"""Layer-wise and prompt-conditioned frozen Qwen2.5-7B document embeddings (GPU box). No price label is read.

Last-layer mean pooling (used so far) is rarely the best place to read a decoder LLM. This writes, for each document:
  mean_L{l}    mean-pooled hidden state of layer l over the first `--tokens` text tokens        (l in --layers)
  prompt_L{l}  hidden state of the last token after the text plus a fixed question about market surprise
Prompt: "\\n\\nQuestion: Relative to what markets expected, is this news hawkish, dovish or neutral, and how
surprising is it? Answer:". Nothing is tuned on prices; selection of the layer is left to the training-set CV of the
downstream kit (`run_text_ridge_kit.py` evaluates every array in the file and reports all of them).

Sources: `--camef-texts texts.jsonl.gz` (event_id/text) or `--fed-dir` (hash-checked train/validation jsonl via
`score_fed_text_stance.load_fed`; test is never read).
"""

import argparse
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPT = "\n\nQuestion: Relative to what markets expected, is this news hawkish, dovish or neutral, and how surprising is it? Answer:"


@torch.no_grad()
def embed(texts, model_dir, tokens, layers, batch, device="cuda"):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
    prompt_ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    order = np.argsort([len(t) for t in texts])
    hidden = model.config.hidden_size
    out = {f"{k}_L{l}": np.zeros((len(texts), hidden), np.float32) for k in ("mean", "prompt") for l in layers}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        body = [tok(texts[j], add_special_tokens=False, truncation=True, max_length=tokens)["input_ids"] for j in idx]
        enc = tok.pad({"input_ids": [b + prompt_ids for b in body]}, return_tensors="pt").to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"]
        last = mask.sum(1) - 1
        body_mask = torch.zeros_like(mask)
        for r, b in enumerate(body):
            body_mask[r, :len(b)] = 1
        bm = body_mask.unsqueeze(-1).float()
        for l in layers:
            h = hs[l].float()
            out[f"mean_L{l}"][idx] = ((h * bm).sum(1) / bm.sum(1)).cpu().numpy()
            out[f"prompt_L{l}"][idx] = h[torch.arange(len(idx)), last].cpu().numpy()
        if (s // batch) % 50 == 0:
            print(f"{s}/{len(order)}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camef-texts")
    p.add_argument("--fed-dir")
    p.add_argument("--qwen", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--layers", default="12,16,20,24,28")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if bool(args.camef_texts) == bool(args.fed_dir):
        raise ValueError("Give exactly one of --camef-texts / --fed-dir")
    if args.camef_texts:
        rows = [json.loads(l) for l in gzip.open(args.camef_texts, "rt", encoding="utf-8")]
        ids, texts = [r["event_id"] for r in rows], [r["text"] for r in rows]
    else:
        import score_fed_text_stance as base
        rows = base.load_fed(args.fed_dir)
        ids, texts = [r["event_id"] for r in rows], [r["text"] for r in rows]
    layers = [int(x) for x in args.layers.split(",")]
    t0 = time.time()
    print(f"{len(ids)} documents", flush=True)
    arrays = embed(texts, args.qwen, args.tokens, layers, args.batch)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "qwen_layers.npz", event_id=np.array(ids), **{k: v.astype(np.float16) for k, v in arrays.items()})
    (out / "qwen_layers_info.json").write_text(json.dumps({"documents": len(ids), "tokens": args.tokens, "layers": layers, "prompt": PROMPT,
                                                           "test_rows_read": 0, "seconds": time.time() - t0}, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
