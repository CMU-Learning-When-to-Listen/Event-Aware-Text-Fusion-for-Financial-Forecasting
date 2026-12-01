#!/usr/bin/env python3
"""Score the Fed text cohort (FED-PXTX-ALL-REL5-v2, train+val only) with a FOMC stance extractor.

Step 1 of the text -> post-release-volatility transfer check (runs on the GPU box):
  * fine-tune RoBERTa-large on the public FOMC hawkish/dovish/neutral sentences (official train split,
    10% dev for epoch selection, seeds given on the command line) - no price label is ever used;
  * split each release's `model_text` into sentences, score every sentence with the tuned model, and
    store document-level aggregates plus mean-pooled embeddings from the tuned and from the frozen
    pretrained RoBERTa-large.
Only features (no source text) are written. The reserved `test.jsonl` is never opened: the loader
refuses any split other than train/val.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fomc_stance_extractor import dev_split  # noqa: E402

SPLITS = ("train", "val")
EXCLUDED = {"stmt_20081029a", "stmt_20140430a"}  # extracted statements are incomplete (dataset README)
EXPECTED_SHA256 = {"train.jsonl": "7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760",
                   "val.jsonl": "b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be"}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])|\n{2,}|\n(?=\s*[-•*]\s)")
MAX_LEN = 128


def load_fed(fed_dir):
    rows = []
    for split in SPLITS:
        path = Path(fed_dir) / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256[path.name]:
            raise ValueError(f"{path.name} does not match the recorded jsonl_sha256")
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["split"] != split:
                raise ValueError("Unexpected split in file")
            if r["event_id"] in EXCLUDED:
                continue
            rows.append({"event_id": r["event_id"], "split": split, "event_type": r["event_type"], "text": r["model_text"]})
    return rows


def sentences_of(text):
    parts = [re.sub(r"\s+", " ", p).strip() for p in SENT_SPLIT.split(text)]
    return [p for p in parts if len(p.split()) >= 4]


def fine_tune(model_dir, train, seed, device, epochs=10, batch=16, lr=1e-5):
    tok = AutoTokenizer.from_pretrained(model_dir)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=3, ignore_mismatched_sizes=True).to(device)
    fit, dev = dev_split(len(train), seed)
    sents, labels = train.sentence.to_numpy(), train.label.to_numpy()
    steps = epochs * int(np.ceil(len(fit) / batch))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    rng = np.random.default_rng(seed)

    def predict(texts):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(texts), 64):
                enc = tok(list(texts[s:s + 64]), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
                out.append(model(**enc).logits.argmax(1).cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit)
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            enc = tok(list(sents[ids]), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.as_tensor(labels[ids], device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        score = f1_score(labels[dev], predict(sents[dev]), average="macro")
        if score > best:
            best, best_state = float(score), {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, tok, best


@torch.no_grad()
def score(model, tok, sents, device, hidden_from, batch=64):
    """Return (softmax probs [n,3], mean-pooled last hidden [n,1024]) for each sentence."""
    probs, embs = [], []
    order = np.argsort([len(s) for s in sents])
    for s in range(0, len(sents), batch):
        ids = order[s:s + batch]
        enc = tok([sents[i] for i in ids], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, output_hidden_states=True)
        hidden = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        embs.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
        if hidden_from == "classifier":
            probs.append(torch.softmax(out.logits.float(), -1).cpu().numpy())
    inv = np.argsort(order)
    embs = np.concatenate(embs)[inv]
    probs = np.concatenate(probs)[inv] if probs else None
    return probs, embs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fomc-dir", required=True, help="dir with the public FOMC stance train.csv")
    parser.add_argument("--fed-dir", required=True, help="dir with Fed train.jsonl / val.jsonl (test.jsonl is never opened)")
    parser.add_argument("--roberta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    docs = load_fed(args.fed_dir)
    doc_sents = [sentences_of(d["text"]) for d in docs]
    flat = [s for ss in doc_sents for s in ss]
    owner = np.repeat(np.arange(len(docs)), [len(ss) for ss in doc_sents])
    print(f"{len(docs)} documents, {len(flat)} sentences, shuffle-free; {time.time() - t0:.0f}s", flush=True)

    def pool(per_sentence):
        return np.stack([per_sentence[owner == i].mean(0) for i in range(len(docs))])

    train = pd.read_csv(Path(args.fomc_dir) / "train.csv")
    arrays = {}
    # frozen pretrained RoBERTa-large embeddings
    tok = AutoTokenizer.from_pretrained(args.roberta)
    frozen = AutoModelForSequenceClassification.from_pretrained(args.roberta, num_labels=3, ignore_mismatched_sizes=True).to(device).eval()
    _, e = score(frozen, tok, flat, device, "embedding")
    arrays["frozen_emb"] = pool(e)
    del frozen
    torch.cuda.empty_cache()
    info = {"seeds": {}}
    for seed in args.seeds:
        model, tok, dev_f1 = fine_tune(args.roberta, train, seed, device)
        p, e = score(model, tok, flat, device, "classifier")
        stats = []
        for i in range(len(docs)):
            q = p[owner == i]
            stats.append(np.concatenate([q.mean(0), q.max(0), (q.argmax(1)[:, None] == np.arange(3)).mean(0), [len(q)]]))
        arrays[f"tuned_stats_seed{seed}"] = np.stack(stats)
        arrays[f"tuned_emb_seed{seed}"] = pool(e)
        info["seeds"][str(seed)] = {"dev_macro_f1": dev_f1}
        print(f"seed {seed}: dev macro-F1 {dev_f1:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    meta = pd.DataFrame([{k: d[k] for k in ("event_id", "split", "event_type")} for d in docs])
    meta["n_sentences"] = [len(s) for s in doc_sents]
    meta["n_words"] = [len(d["text"].split()) for d in docs]
    meta.to_csv(out / "doc_meta.csv", index=False)
    np.savez(out / "doc_features.npz", **arrays)
    info.update({"documents": len(docs), "sentences": len(flat), "labels_note": "FOMC dataset order: 0 dovish, 1 hawkish, 2 neutral (to be confirmed in analysis)",
                 "test_rows_read": 0, "stats_columns": "mean_p(3), max_p(3), argmax_share(3), n_sentences"})
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
