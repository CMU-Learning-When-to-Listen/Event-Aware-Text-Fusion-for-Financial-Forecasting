#!/usr/bin/env python3
"""End-to-end residual-exclusive fine-tuning of a text encoder on CAMEF event summaries (one A100, resumable per run).

Model     g(text) = Linear(pool(encoder(text))) with a zero-initialised head, 32 outputs: 16 targets x 2 horizons
          (h = 0 same-session and h = 1 next-session; 2-year yield, 10-year yield, log VIX, market return, 12 industry
          relative returns, all standardised). Epoch 0 is therefore exactly the no-text baseline.
Target    baseline residual R = Y - B per session (B: no-text ridge baseline, `build_direction_ft_targets.py`); every event
          inherits the residual of the session it is assigned to. Loss: masked mean squared error on R only (no auxiliary
          or alignment loss: the planted-signal test showed they cost sensitivity).
Selection date-blocked hold-out: the last 15% of training sessions (5-session purge before it) are never trained on; the
          checkpoint with the best hold-out gain (mean R^2 minus mean squared error of R - g) is kept, epoch 0 (g = 0) if no
          checkpoint is positive. Validation events are scored only at checkpoints that improve the hold-out.
Control   `--arm shuf`: texts are permuted among training and hold-out events of the same event type (pairing broken, same
          selection protocol); validation text stays real.
Backbones roberta (full fine-tune, mean pool) and qwen (LoRA, last-token pool).
Validation events are never used for any choice. Test events are not loaded.
"""

import argparse
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|"
          "Aug|Sep|Sept|Oct|Nov|Dec")


def mask(text):
    """Remove dates and numbers (same rule as label_camef_direction.py --mask)."""
    text = re.sub(rf"\b({MONTHS})\b\.?(\s+\d{{1,2}}(st|nd|rd|th)?)?(,?\s+(19|20)\d\d)?", "[DATE]", text)
    text = re.sub(r"\b(19|20)\d\d\b", "[YEAR]", text)
    text = re.sub(r"\d[\d,\.]*", "#", text)
    return text


def load_texts(path):
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            out[r["event_id"]] = r["text"]
    return out


class Net(nn.Module):
    def __init__(self, args, tok):
        super().__init__()
        self.kind = args.backbone
        if args.backbone == "roberta":
            self.enc = AutoModel.from_pretrained(args.model)
            dim = self.enc.config.hidden_size
        else:
            from peft import LoraConfig, get_peft_model
            base = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16)
            base.gradient_checkpointing_enable()
            base.enable_input_require_grads()
            cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                             target_modules=["q_proj", "v_proj"], bias="none")
            self.enc = get_peft_model(base, cfg)
            for p in self.enc.parameters():
                if p.requires_grad:
                    p.data = p.data.float()  # LoRA weights in fp32, base weights stay bf16
            dim = base.config.hidden_size
        self.head = nn.Linear(dim, 32)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, att):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        if self.kind == "roberta":
            m = att.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            pooled = h[:, -1, :]  # left padding: last position is the last real token
        return self.head(pooled.float())


def batches(tok, texts, order, bs, max_len, device):
    for i in range(0, len(order), bs):
        ix = order[i : i + bs]
        enc = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield ix, enc["input_ids"].to(device), enc["attention_mask"].to(device)


@torch.no_grad()
def predict(net, tok, texts, idx, args):
    net.eval()
    out = np.zeros((len(idx), 32), dtype=np.float32)
    order = np.argsort([len(texts[j]) for j in idx])
    pos = {j: k for k, j in enumerate(idx)}
    for ix, ids, att in batches(tok, texts, [idx[o] for o in order], args.bs * 2, args.max_len, "cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(ids, att).float().cpu().numpy()
        for j, pj in zip(ix, p):
            out[pos[j]] = pj
    net.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["roberta", "qwen"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", choices=["real", "shuf"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--eval-every", type=float, default=0.5, help="fraction of an epoch between evaluations")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit-steps", type=int, default=0, help="smoke test: stop after this many steps")
    ap.add_argument("--mask", action="store_true", help="remove dates and numbers from all texts")
    ap.add_argument("--save-final", action="store_true", help="also store validation predictions of the last step (no early stopping)")
    ap.add_argument("--save-steps", default="", help="comma-separated steps at which validation predictions are also stored (no selection)")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        print("exists, skipping", out)
        return
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    T = np.load(args.targets, allow_pickle=True)
    eid, esess, etype, etrain = T["event_id"], T["event_session"], T["event_type"], T["event_train"]
    Y, B, trv, vav = T["Y"], T["B"], T["trv"], T["vav"]
    R = (Y - B).reshape(len(Y), 32)  # (session, 32): h0 targets then h1 targets
    M = np.concatenate([np.repeat(trv[:, [0]], 16, 1), np.repeat(trv[:, [1]], 16, 1)], 1)  # train-valid mask
    R = np.where(M, R, 0.0)
    texts_by_id = load_texts(args.texts)
    keep = np.array([e in texts_by_id for e in eid])
    texts = [texts_by_id.get(e, "") for e in eid]
    if args.mask:
        texts = [mask(t) for t in texts]
    if args.backbone == "qwen":
        texts = [f"Event summary:\n{t}\nEffect on markets:" for t in texts]

    tr_all = np.where(etrain & keep & M[esess].any(1))[0]
    sess_sorted = np.sort(esess[tr_all])
    s_cut = sess_sorted[int(0.85 * len(sess_sorted))]
    ho = tr_all[esess[tr_all] >= s_cut]
    tr = tr_all[esess[tr_all] < s_cut - 5]
    va = np.where(~etrain & keep)[0]
    print(f"train {len(tr)} holdout {len(ho)} val {len(va)} s_cut {s_cut}", flush=True)

    if args.arm == "shuf":  # break the text pairing within event type among train + holdout events
        pool = np.concatenate([tr, ho])
        perm_texts = list(texts)
        for t in np.unique(etype[pool]):
            ii = pool[etype[pool] == t]
            sh = rng.permutation(ii)
            for a, b in zip(ii, sh):
                perm_texts[a] = texts[b]
        texts_train = perm_texts
    else:
        texts_train = texts

    tok = AutoTokenizer.from_pretrained(args.model)
    if args.backbone == "qwen":
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
    net = Net(args, tok).cuda()
    if args.backbone == "roberta":
        net.enc.to("cuda")
    params = [{"params": [p for p in net.enc.parameters() if p.requires_grad], "lr": args.lr},
              {"params": net.head.parameters(), "lr": args.head_lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(tr) / args.bs))
    total = int(args.epochs * steps_per_epoch)
    eval_steps = max(1, int(args.eval_every * steps_per_epoch))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    Rt = torch.tensor(R, dtype=torch.float32)
    Mt = torch.tensor(M, dtype=torch.float32)

    def holdout_gain(pred_ho):
        r = R[esess[ho]]
        m = M[esess[ho]]
        return float((((r ** 2) - (r - pred_ho) ** 2) * m).sum() / m.sum())

    best = {"gain": 0.0, "step": 0, "val": np.zeros((len(va), 32), np.float32)}
    trace = [(0, 0.0)]
    save_steps = {int(s) for s in args.save_steps.split(",") if s}
    fixed = {}
    t0 = time.time()
    step = 0
    net.train()
    while step < total:
        order = rng.permutation(tr)
        for ix, ids, att in batches(tok, texts_train, order, args.bs, args.max_len, "cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(ids, att)
            r = Rt[esess[ix]].cuda()
            m = Mt[esess[ix]].cuda()
            loss = (((pred.float() - r) ** 2) * m).sum() / m.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % eval_steps == 0 or step == total or (args.limit_steps and step >= args.limit_steps):
                g = holdout_gain(predict(net, tok, texts, list(ho), args))
                trace.append((step, g))
                print(f"EVAL step {step} holdout_gain {g:+.5f} best {best['gain']:+.5f} {time.time() - t0:.0f}s", flush=True)
                if g > best["gain"]:
                    best = {"gain": g, "step": step, "val": predict(net, tok, texts, list(va), args)}
                if step in save_steps:
                    fixed[f"val_step{step}"] = predict(net, tok, texts, list(va), args)
            if step >= total or (args.limit_steps and step >= args.limit_steps):
                break
        if args.limit_steps and step >= args.limit_steps:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = dict(fixed)
    if args.save_final and not args.limit_steps:
        extra["val_final"] = predict(net, tok, texts, list(va), args)
    np.savez(out, val_event_id=eid[va], val_pred=best["val"], **extra, best_step=best["step"], best_gain=best["gain"],
             trace=np.array(trace), args=json.dumps(vars(args)), seconds=time.time() - t0)
    print("saved", out, "best step", best["step"], "gain", best["gain"], flush=True)


if __name__ == "__main__":
    main()
