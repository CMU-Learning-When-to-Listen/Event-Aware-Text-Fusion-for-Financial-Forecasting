#!/usr/bin/env python3
"""Unattended, resumable queue for the FOMC stance extractor study (about 5-6 GPU hours on one A100).

Stage 1 (seeds 0-4, both splits): frozen probe, a LoRA grid (rank x lr, plus an all-linear variant),
and frozen-encoder Q-Former readers (queries x lr). Configs are compared ONLY by mean dev macro-F1.
Stage 2: the dev-selected LoRA and Q-Former configs and the probe are refit on fresh seeds
(100-109 by default) and scored on test; these are the headline numbers. Stage 1 also stores test scores, but
they are never used to choose anything.

Every finished unit is appended to results.jsonl, so a restart resumes. Wall-clock limits keep the run
inside the budget: no new stage-1 unit starts after --stage1-hours, no new unit after --deadline-hours.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fomc_stance_extractor import (  # noqa: E402
    dev_split, load_split, metrics, paired_bootstrap, bootstrap, run_lora, run_probe,
)

LORA_GRID = [("lora_r8_lr2e-4_qv", 8, 2e-4, ("q_proj", "v_proj")),
             ("lora_r4_lr1e-4_qv", 4, 1e-4, ("q_proj", "v_proj")),
             ("lora_r4_lr5e-4_qv", 4, 5e-4, ("q_proj", "v_proj")),
             ("lora_r16_lr1e-4_qv", 16, 1e-4, ("q_proj", "v_proj")),
             ("lora_r16_lr5e-4_qv", 16, 5e-4, ("q_proj", "v_proj")),
             ("lora_r32_lr1e-4_qv", 32, 1e-4, ("q_proj", "v_proj")),
             ("lora_r32_lr5e-4_qv", 32, 5e-4, ("q_proj", "v_proj")),
             ("lora_r8_lr2e-4_all", 8, 2e-4,
              ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))]
QF_GRID = [(f"qf_q{q}_lr{lr}", q, float(lr)) for q in (1, 4, 16) for lr in ("3e-4", "1e-3")]


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q, kv, pad):
        q = q + self.attn(self.n1(q), kv, kv, key_padding_mask=pad, need_weights=False)[0]
        return q + self.ffn(self.n2(q))


class QFormerReader(nn.Module):
    """Learned queries read frozen token states by cross-attention; mean over queries; linear head."""

    def __init__(self, d_in, n_queries, d=256, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.queries = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, 3))

    def forward(self, tokens, mask):
        kv = self.proj(tokens)
        q = self.queries.unsqueeze(0).expand(len(kv), -1, -1)
        for block in self.blocks:
            q = block(q, kv, ~mask)
        return self.out(q.mean(1))


def fresh_base(model_dir, device):
    base = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float32).to(device)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    return base


@torch.no_grad()
def token_states(base, tokenizer, sentences, device, batch=64, max_length=128):
    hidden, masks = [], []
    for start in range(0, len(sentences), batch):
        enc = tokenizer(list(sentences[start:start + batch]), padding="max_length", truncation=True,
                        max_length=max_length, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = base(**enc).last_hidden_state
        hidden.append(out.to(torch.float16))
        masks.append(enc["attention_mask"].bool())
    return torch.cat(hidden), torch.cat(masks)


def run_qformer(cache, train, test, seed, n_queries, lr, device, epochs=30, batch=32):
    tokens, mask = cache["train"]
    test_tokens, test_mask = cache["test"]
    torch.manual_seed(seed)
    model = QFormerReader(tokens.shape[-1], n_queries).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    y_all = train.label.to_numpy()
    y = torch.as_tensor(y_all, device=device)
    fit, dev = dev_split(len(train), seed)
    rng = np.random.default_rng(seed)
    best = {"dev_macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit)
        for start in range(0, len(order), batch):
            ids = torch.as_tensor(order[start:start + batch], device=device)
            loss = nn.functional.cross_entropy(model(tokens[ids].float(), mask[ids]), y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            d_ids = torch.as_tensor(dev, device=device)
            dev_pred = model(tokens[d_ids].float(), mask[d_ids]).argmax(1).cpu().numpy()
            score = f1_score(y_all[dev], dev_pred, average="macro")
            if score > best["dev_macro_f1"]:
                test_pred = torch.cat([model(test_tokens[i:i + 128].float(), test_mask[i:i + 128]).argmax(1)
                                       for i in range(0, len(test_tokens), 128)]).cpu().numpy()
                best = {"dev_macro_f1": float(score), "epoch": epoch, "pred": test_pred}
    pred = best.pop("pred")
    return pred, best


class Queue:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.results_path = self.out / "results.jsonl"
        self.done = {}
        if self.results_path.exists():
            for line in self.results_path.read_text().splitlines():
                r = json.loads(line)
                self.done[(r["stage"], r["split"], r["seed"], r["config"])] = r
        state_path = self.out / "state.json"
        if state_path.exists():
            self.t0 = json.loads(state_path.read_text())["t0"]
        else:
            self.t0 = time.time()
            state_path.write_text(json.dumps({"t0": self.t0}))
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.data = {s: load_split(args.data_dir, s) for s in ("official", "temporal")}
        self.caches = {}
        self.device = "cuda"

    def elapsed_h(self):
        return (time.time() - self.t0) / 3600

    def log(self, message):
        print(f"[{self.elapsed_h():5.2f}h] {message}", flush=True)

    def cache(self, split):
        if split not in self.caches:
            train, test = self.data[split]
            base = fresh_base(self.args.model_dir, self.device)
            self.caches[split] = {
                "train": token_states(base, self.tokenizer, train.sentence.to_numpy(), self.device),
                "test": token_states(base, self.tokenizer, test.sentence.to_numpy(), self.device)}
            del base
            torch.cuda.empty_cache()
        return self.caches[split]

    def run_unit(self, stage, split, seed, config, limit_h):
        key = (stage, split, seed, config)
        if key in self.done:
            return self.done[key]
        if self.elapsed_h() > limit_h:
            return None
        train, test = self.data[split]
        y_test = test.label.to_numpy()
        started = time.time()
        if config == "probe":
            base = fresh_base(self.args.model_dir, self.device)
            pred, info = run_probe(base, self.tokenizer, train, test, seed, self.device)
            del base
        elif config.startswith("lora"):
            _, rank, lr, targets = next(c for c in LORA_GRID if c[0] == config)
            base = fresh_base(self.args.model_dir, self.device)
            pred, info = run_lora(base, self.tokenizer, train, test, seed, self.device, rank,
                                  self.args.lora_epochs, lr, 16, targets)
            del base
        else:
            _, n_queries, lr = next(c for c in QF_GRID if c[0] == config)
            pred, info = run_qformer(self.cache(split), train, test, seed, n_queries, lr, self.device,
                                     epochs=self.args.qf_epochs)
        torch.cuda.empty_cache()
        record = {"stage": stage, "split": split, "seed": seed, "config": config, **metrics(y_test, pred),
                  "dev_macro_f1": info["dev_macro_f1"], "epoch": info.get("epoch"),
                  "seconds": round(time.time() - started, 1), "pred": [int(v) for v in pred]}
        with open(self.results_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        self.done[key] = record
        self.log(f"stage{stage} {split} seed{seed} {config}: dev F1 {record['dev_macro_f1']:.3f} "
                 f"test acc {record['accuracy']:.3f} ({record['seconds']}s)")
        return record

    def stage1(self):
        lora = LORA_GRID[:self.args.max_lora]
        qf = QF_GRID[:self.args.max_qf]
        for seed in self.args.seeds:
            for split in ("official", "temporal"):
                for config in (["probe", lora[0][0]] + [c[0] for c in qf] + [c[0] for c in lora[1:]]):
                    self.run_unit(1, split, seed, config, self.args.stage1_hours)

    def select(self, split, prefix):
        rows = [r for r in self.done.values() if r["stage"] == 1 and r["split"] == split and r["config"].startswith(prefix)]
        configs = sorted({r["config"] for r in rows})
        seeds_by_config = {c: {r["seed"] for r in rows if r["config"] == c} for c in configs}
        common = set.intersection(*seeds_by_config.values()) if configs else set()
        if not common:
            return None, {}
        table = {c: float(np.mean([r["dev_macro_f1"] for r in rows if r["config"] == c and r["seed"] in common]))
                 for c in configs}
        return max(table, key=lambda c: (table[c], -configs.index(c))), {"common_seeds": sorted(common), "mean_dev_macro_f1": table}

    def stage2(self):
        summary = {"selection": {}, "splits": {}, "partial": False}
        for split in ("official", "temporal"):
            best_lora, info_l = self.select(split, "lora")
            best_qf, info_q = self.select(split, "qf")
            summary["selection"][split] = {"lora": best_lora, "qformer": best_qf, "lora_table": info_l, "qformer_table": info_q}
            arms = {"probe": "probe", "lora": best_lora, "qformer": best_qf}
            final_seeds = list(range(100, 100 + self.args.final_seeds))
            for seed in final_seeds:
                for config in arms.values():
                    if config and self.run_unit(2, split, seed, config, self.args.deadline_hours) is None:
                        summary["partial"] = True
            y = self.data[split][1].label.to_numpy()
            block = {"test_rows": int(len(y)), "majority_accuracy": float(max(np.bincount(y)) / len(y)), "arms": {}}
            votes = {}
            for arm, config in arms.items():
                recs = [self.done[(2, split, s, config)] for s in final_seeds if (2, split, s, config) in self.done] if config else []
                if not recs:
                    continue
                preds = np.stack([np.array(r["pred"]) for r in recs])
                votes[arm] = np.array([np.bincount(col, minlength=3).argmax() for col in preds.T])
                block["arms"][arm] = {"config": config, "seeds": len(recs),
                                      "accuracy_mean": float(np.mean([r["accuracy"] for r in recs])),
                                      "accuracy_std": float(np.std([r["accuracy"] for r in recs])),
                                      "macro_f1_mean": float(np.mean([r["macro_f1"] for r in recs])),
                                      "vote_accuracy": float((votes[arm] == y).mean())}
            block["vote_accuracy_interval_95"] = bootstrap(y, votes) if votes else {}
            block["paired_vote_accuracy_difference"] = {}
            for a, b in (("lora", "probe"), ("qformer", "probe"), ("lora", "qformer")):
                if a in votes and b in votes:
                    mean, interval = paired_bootstrap(y, votes[a], votes[b])
                    block["paired_vote_accuracy_difference"][f"{a}_minus_{b}"] = {"mean": mean, "interval_95": interval}
            summary["splits"][split] = block
        summary["hours"] = round(self.elapsed_h(), 2)
        (self.out / "final.json").write_text(json.dumps(summary, indent=2) + "\n")
        self.log("final.json written")
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--final-seeds", type=int, default=10)
    parser.add_argument("--lora-epochs", type=int, default=12)
    parser.add_argument("--qf-epochs", type=int, default=30)
    parser.add_argument("--stage1-hours", type=float, default=5.0)
    parser.add_argument("--deadline-hours", type=float, default=7.2)
    parser.add_argument("--max-lora", type=int, default=len(LORA_GRID))
    parser.add_argument("--max-qf", type=int, default=len(QF_GRID))
    args = parser.parse_args()
    queue = Queue(args)
    queue.log("start")
    queue.stage1()
    queue.stage2()
    queue.log("done")


if __name__ == "__main__":
    main()
