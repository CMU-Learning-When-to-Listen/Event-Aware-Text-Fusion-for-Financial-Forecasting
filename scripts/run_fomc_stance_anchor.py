#!/usr/bin/env python3
"""Reference points for the FOMC stance extractor study (resumable, one A100).

Same data, splits, dev-selection rule and test protocol as `run_fomc_stance_overnight.py`
(fresh seeds 100+). Hyperparameters here are fixed in advance, not tuned on test:
  roberta_large / finbert   full fine-tune of a standard encoder classifier (Shah et al. 2023 used RoBERTa-large)
  qwen7b_probe              frozen Qwen2.5-7B mean pool + logistic regression
  qwen7b_lora               Qwen2.5-7B + the LoRA config the Llama-3.2-1B dev grid selected for each split
  llama1b_lora_shuffled     control: Llama-3.2-1B LoRA trained on permuted labels (test labels stay true)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fomc_stance_extractor import dev_split, load_split, metrics, run_lora, run_probe  # noqa: E402

ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SELECTED = {"official": (8, 2e-4, ("q_proj", "v_proj")), "temporal": (8, 2e-4, ALL_LINEAR)}  # from the 1B dev grid
ENCODERS = {"roberta_large": ("roberta-large", 1e-5), "finbert": ("finbert", 2e-5)}


def run_encoder_ft(model_dir, train, test, seed, lr, device, epochs=10, batch=16):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=3, ignore_mismatched_sizes=True).to(device)
    fit, dev = dev_split(len(train), seed)
    sentences = train.sentence.to_numpy()
    labels = train.label.to_numpy()
    steps = epochs * int(np.ceil(len(fit) / batch))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    rng = np.random.default_rng(seed)

    def predict(texts):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(texts), 64):
                enc = tokenizer(list(texts[s:s + 64]), padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                out.append(model(**enc).logits.argmax(1).cpu().numpy())
        return np.concatenate(out)

    best = {"dev_macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit)
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            enc = tokenizer(list(sentences[ids]), padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.as_tensor(labels[ids], device=device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        score = f1_score(labels[dev], predict(sentences[dev]), average="macro")
        if score > best["dev_macro_f1"]:
            best = {"dev_macro_f1": float(score), "epoch": epoch, "pred": predict(test.sentence.to_numpy())}
    pred = best.pop("pred")
    del model
    return pred, best


def load_frozen(model_dir, dtype, device):
    base = AutoModel.from_pretrained(model_dir, torch_dtype=dtype).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    return base


class Queue:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "results.jsonl"
        self.done = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.done[(r["split"], r["seed"], r["config"])] = r
        self.t0 = time.time()
        self.data = {s: load_split(args.data_dir, s) for s in ("official", "temporal")}
        self.device = "cuda"

    def log(self, msg):
        print(f"[{(time.time() - self.t0) / 3600:5.2f}h] {msg}", flush=True)

    def unit(self, split, seed, config):
        key = (split, seed, config)
        if key in self.done:
            return
        train, test = self.data[split]
        y_test = test.label.to_numpy()
        started = time.time()
        models = Path(self.args.models_dir)
        if config in ENCODERS:
            name, lr = ENCODERS[config]
            pred, info = run_encoder_ft(models / name, train, test, seed, lr, self.device)
        elif config == "qwen7b_probe":
            tokenizer = AutoTokenizer.from_pretrained(models / "Qwen2.5-7B")
            base = load_frozen(models / "Qwen2.5-7B", torch.bfloat16, self.device)
            pred, info = run_probe(base, tokenizer, train, test, seed, self.device)
            del base
        elif config == "qwen7b_lora":
            rank, lr, targets = SELECTED[split]
            tokenizer = AutoTokenizer.from_pretrained(models / "Qwen2.5-7B")
            base = load_frozen(models / "Qwen2.5-7B", torch.bfloat16, self.device)
            pred, info = run_lora(base, tokenizer, train, test, seed, self.device, rank, self.args.lora_epochs, lr, 16, targets)
            del base
        elif config == "llama1b_lora_shuffled":
            rank, lr, targets = SELECTED[split]
            tokenizer = AutoTokenizer.from_pretrained(self.args.llama_dir)
            tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
            base = load_frozen(self.args.llama_dir, torch.float32, self.device)
            shuffled = train.copy()
            shuffled["label"] = np.random.default_rng(seed).permutation(train.label.to_numpy())
            pred, info = run_lora(base, tokenizer, shuffled, test, seed, self.device, rank, self.args.lora_epochs, lr, 16, targets)
            del base
        else:
            raise ValueError(config)
        torch.cuda.empty_cache()
        record = {"split": split, "seed": seed, "config": config, **metrics(y_test, pred),
                  "dev_macro_f1": info["dev_macro_f1"], "epoch": info.get("epoch"),
                  "seconds": round(time.time() - started, 1), "pred": [int(v) for v in pred]}
        with open(self.path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        self.done[key] = record
        self.log(f"{split} seed{seed} {config}: dev F1 {record['dev_macro_f1']:.3f} test acc {record['accuracy']:.3f} ({record['seconds']}s)")

    def run(self, configs, seeds):
        for config in configs:  # cheap, informative arms first
            for seed in seeds:
                for split in ("official", "temporal"):
                    if (time.time() - self.t0) / 3600 > self.args.deadline_hours:
                        self.log("deadline reached; stopping")
                        return
                    self.unit(split, seed, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--llama-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103, 104])
    parser.add_argument("--configs", nargs="+",
                        default=["llama1b_lora_shuffled", "roberta_large", "finbert", "qwen7b_probe", "qwen7b_lora"])
    parser.add_argument("--lora-epochs", type=int, default=15)
    parser.add_argument("--deadline-hours", type=float, default=7.0)
    args = parser.parse_args()
    queue = Queue(args)
    queue.log("start")
    queue.run(args.configs, args.seeds)
    queue.log("done")


if __name__ == "__main__":
    main()
