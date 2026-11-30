#!/usr/bin/env python3
"""Hawkish/dovish/neutral sentence classification with a frozen vs LoRA-tuned Llama encoder.

Question: does tuning the text encoder improve extraction of FOMC stance, measured on a text-only
task with labels that do not use market outcomes? Data: gtfintechlab/fomc_communication (Shah et al.,
ACL 2023; CC BY-NC 4.0; not committed). Arms (one change at a time):
  probe  frozen encoder, mean-pooled last hidden state, standardized logistic regression
  lora   same encoder with rank-r LoRA on q/v projections, mean pool, linear head
Selection uses a dev split carved from train only. Test sentences are scored once per run.
Two splits: `official` (random train/test from the dataset) and `temporal` (train <= 2015, test >= 2016).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

LABELS = {0: "dovish", 1: "hawkish", 2: "neutral"}


def load_split(data_dir, split):
    train = pd.read_csv(Path(data_dir) / "train.csv")
    test = pd.read_csv(Path(data_dir) / "test.csv")
    if split == "official":
        return train, test
    pooled = pd.concat([train, test], ignore_index=True)
    return pooled[pooled.year <= 2015].reset_index(drop=True), pooled[pooled.year >= 2016].reset_index(drop=True)


def dev_split(n, seed, fraction=0.1):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    cut = int(n * fraction)
    return order[cut:], order[:cut]


def embed(model, tokenizer, sentences, device, batch=64, grad=False):
    out = []
    for start in range(0, len(sentences), batch):
        enc = tokenizer(list(sentences[start:start + batch]), padding=True, truncation=True, max_length=128,
                        return_tensors="pt").to(device)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        out.append(((hidden * mask).sum(1) / mask.sum(1)).float())
    return torch.cat(out) if grad else torch.cat(out).cpu().numpy()


def metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}


def run_probe(model, tokenizer, train, test, seed, device):
    features = embed(model, tokenizer, train.sentence.to_numpy(), device)
    test_features = embed(model, tokenizer, test.sentence.to_numpy(), device)
    fit, dev = dev_split(len(train), seed)
    y = train.label.to_numpy()
    best = None
    for c in (0.001, 0.01, 0.1, 1.0):
        scaler = StandardScaler().fit(features[fit])
        clf = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(features[fit]), y[fit])
        score = f1_score(y[dev], clf.predict(scaler.transform(features[dev])), average="macro")
        if best is None or score > best[0]:
            best = (score, c)
    scaler = StandardScaler().fit(features[fit])
    clf = LogisticRegression(C=best[1], max_iter=2000).fit(scaler.transform(features[fit]), y[fit])
    return clf.predict(scaler.transform(test_features)), {"selected_C": best[1], "dev_macro_f1": float(best[0])}


def run_lora(base, tokenizer, train, test, seed, device, rank, epochs, lr, batch, targets=("q_proj", "v_proj")):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                            target_modules=list(targets)))
    head = torch.nn.Linear(base.config.hidden_size, 3).to(device)
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr},
              {"params": head.parameters(), "lr": 1e-3}]
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    fit, dev = dev_split(len(train), seed)
    sentences = train.sentence.to_numpy()
    y = torch.as_tensor(train.label.to_numpy(), device=device)
    rng = np.random.default_rng(seed)
    best = {"dev_macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            logits = head(embed(model, tokenizer, sentences[ids], device, batch=len(ids), grad=True))
            loss = torch.nn.functional.cross_entropy(logits, y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_pred = head(torch.as_tensor(embed(model, tokenizer, sentences[dev], device), device=device)).argmax(1).cpu().numpy()
            score = f1_score(train.label.to_numpy()[dev], dev_pred, average="macro")
            if score > best["dev_macro_f1"]:
                test_pred = head(torch.as_tensor(embed(model, tokenizer, test.sentence.to_numpy(), device),
                                                 device=device)).argmax(1).cpu().numpy()
                best = {"dev_macro_f1": float(score), "epoch": epoch, "pred": test_pred}
    pred = best.pop("pred")
    return pred, best


def bootstrap(y, preds, n=2000, seed=23):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(y), size=(n, len(y)))
    out = {}
    for name, pred in preds.items():
        correct = (pred == y).astype(float)
        out[name] = np.quantile(correct[idx].mean(1), [0.025, 0.975]).tolist()
    return out


def paired_bootstrap(y, a, b, n=2000, seed=23):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(y), size=(n, len(y)))
    diff = ((a == y).astype(float) - (b == y).astype(float))
    return float(diff.mean()), np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", nargs="+", default=["official", "temporal"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    results = {"config": vars(args), "runs": {}}
    for split in args.splits:
        train, test = load_split(args.data_dir, split)
        y_test = test.label.to_numpy()
        record = {"train_rows": len(train), "test_rows": len(test),
                  "train_label_counts": train.label.value_counts().sort_index().to_dict(),
                  "test_label_counts": test.label.value_counts().sort_index().to_dict(), "seeds": {}}
        record["majority_test_accuracy"] = float(max(np.bincount(y_test)) / len(y_test))
        all_pred = {"probe": [], "lora": []}
        for seed in args.seeds:
            base = AutoModel.from_pretrained(args.model_dir, torch_dtype=torch.float32).to(device)
            base.eval()
            for p in base.parameters():
                p.requires_grad_(False)
            pred_p, info_p = run_probe(base, tokenizer, train, test, seed, device)
            pred_l, info_l = run_lora(base, tokenizer, train, test, seed, device, args.rank, args.epochs, args.lr, args.batch)
            record["seeds"][str(seed)] = {"probe": {**metrics(y_test, pred_p), **info_p},
                                          "lora": {**metrics(y_test, pred_l), **info_l}}
            all_pred["probe"].append(pred_p)
            all_pred["lora"].append(pred_l)
            print(split, seed, record["seeds"][str(seed)], flush=True)
            del base
            torch.cuda.empty_cache()
        for arm in all_pred:
            vals = [record["seeds"][str(s)][arm] for s in args.seeds]
            record[f"{arm}_mean"] = {k: float(np.mean([v[k] for v in vals])) for k in ("accuracy", "macro_f1")}
        # Seed-averaged accuracy intervals and a paired contrast use the first seed's predictions plus the vote.
        votes = {arm: np.array([np.bincount(col, minlength=3).argmax() for col in np.stack(all_pred[arm]).T])
                 for arm in all_pred}
        record["vote_accuracy"] = {arm: float((votes[arm] == y_test).mean()) for arm in votes}
        record["accuracy_interval_95"] = bootstrap(y_test, votes)
        diff, interval = paired_bootstrap(y_test, votes["lora"], votes["probe"])
        record["lora_minus_probe_accuracy_vote"] = {"mean": diff, "interval_95": interval}
        results["runs"][split] = record
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({s: {k: r[k] for k in ("probe_mean", "lora_mean", "vote_accuracy", "majority_test_accuracy")}
                      for s, r in results["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()
