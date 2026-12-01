#!/usr/bin/env python3
"""Residual-exclusive text reader for the post-release volatility premium (GPU box, train fit, validation score).

Model change (formula). Previous transfer test: premium = f(type) + ridge(text features) with text and
price-side effects fitted together, and the signed return as the hard target. Here:

    premium_h(release) = b_h[type] + g_h(reader(text))            h = 20, 30 minutes
    b_h[type]  weighted training mean of the premium per event type; FROZEN. It is the price-side
               expectation (the premium is already measured against the ordinary-day volatility model).
    g_h        text branch; it is supervised only by the residual R_h = premium_h - b_h[type]
               (REST-TS-style residual-exclusive supervision; zero-initialised head, so epoch 0 = baseline).
    reader     sentence encoder -> attention pooling over a release's sentences -> z.
    L = L_res + lam_aux * L_aux + lam_align * L_align
    L_aux      text-internal labels only (no price): mean tone (hawkish - dovish probability), neutral share,
               novelty (1 - cosine to the previous same-type release), tone x novelty (after Doh-Song-Yang).
    L_align    InfoNCE between the text vector and an encoding of the price context known at the decision
               time (pre-release volatilities, ordinary-day clock volatility), as in M2VN's alignment loss.

Stage A (cached): sentence embeddings (frozen vs stance-tuned RoBERTa-large) with a small trainable reader;
  8 arms (2 encoders x 4 objectives), hyper-parameters and epochs by date-blocked 5-fold CV on train only.
Stage B (end-to-end): stance-tuned RoBERTa-large + LoRA trained through the reader with the residual loss;
  3 arms, epochs by early stopping on a date-blocked 20% hold-out of train (different per seed).
Every arm is also trained with the text <-> target pairing broken (text permuted within event type among
training releases); that control has the same selection protocol. Seeds are averaged into one ensemble.

Pre-registered primary arms: A `tuned/res+aux+align` and B `res+aux+align`. A text effect is claimed only if the
ensemble validation gain over the baseline b_h[type] has a 10-date block-bootstrap interval above zero AND the
real arm beats its pair-broken control (paired interval above zero). All other arms are ablations.
Diagnostics: effective rank of the pooled text vectors on validation, prediction divergence delta (mean |g(real) -
g(text permuted within type)| / sd of residual), loss-gradient norm ratio (Stage A).
The reserved test split is never read.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HORIZONS = (20, 30)
OBJECTIVES = {"res": (0.0, 0.0), "res+aux": (1.0, 0.0), "res+align": (0.0, 0.5), "res+aux+align": (1.0, 0.5)}
A_ARMS = [(e, o) for e in ("frozen", "tuned") for o in OBJECTIVES]
B_ARMS = ["res", "res+aux", "res+aux+align"]
CFG_GRID = [{"d": d, "wd": wd} for d in (16, 64) for wd in (1e-2, 1e-1)]
CKPTS = (10, 20, 40, 80)
TARGET_COLS = [f"premium{h}" for h in HORIZONS]  # `--target-cols` overrides (two columns = two heads)
BAG, CAP, LR, DROP, BATCH = 0.5, 256, 2e-3, 0.3, 32
TAU = 0.2
PRIMARY = {"A": "tuned/res+aux+align", "B": "res+aux+align"}


# ----------------------------------------------------------------------------- data
def load_data(work):
    t = pd.read_csv(Path(work) / "targets.csv").sort_values("event_id").reset_index(drop=True)
    z = np.load(Path(work) / "sentence_states.npz")
    if not (z["event_id"] == t.event_id.to_numpy().astype(str)).all():
        raise ValueError("Cached sentence states and targets disagree on documents")
    owner = z["owner"]
    n = len(t)
    starts, ends = np.searchsorted(owner, np.arange(n)), np.searchsorted(owner, np.arange(n), side="right")
    if (ends - starts).min() < 1:
        raise ValueError("Document without sentences")
    split = t.split.to_numpy()
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    types = t.event_type.to_numpy()
    w = t.weight.to_numpy(float)
    y = t[TARGET_COLS].to_numpy(float)
    base = np.zeros_like(y)
    for ty in set(types):
        m = tr[types[tr] == ty]
        mean = np.average(y[m], axis=0, weights=w[m]) if len(m) else np.average(y[tr], axis=0, weights=w[tr])
        base[types == ty] = mean
    probs = z["probs"]
    tone = np.array([(probs[s:e, 1] - probs[s:e, 0]).mean() for s, e in zip(starts, ends)])
    neutral = np.array([probs[s:e, 2].mean() for s, e in zip(starts, ends)])
    fe = z["frozen"].astype(np.float32)
    doc = np.stack([fe[s:e].mean(0) for s, e in zip(starts, ends)])
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)
    nov = np.full(n, np.nan)
    when = pd.to_datetime(t.market_et).to_numpy()
    for ty in set(types):
        ids = np.flatnonzero(types == ty)
        ids = ids[np.argsort(when[ids])]
        for a, b in zip(ids[:-1], ids[1:]):
            nov[b] = 1 - float(doc[a] @ doc[b])
        if len(ids) > 1:
            nov[ids[0]] = np.nanmean(nov[ids[1:]])
    nov = np.where(np.isnan(nov), np.nanmean(nov), nov)
    aux = np.stack([tone, neutral, nov, tone * nov], axis=1)
    aux = (aux - aux[tr].mean(0)) / (aux[tr].std(0) + 1e-8)
    ctx = t[["ctx_p35", "ctx_p12", "ctx_d20", "ctx_clock"]].to_numpy(float)
    ctx = (ctx - ctx[tr].mean(0)) / (ctx[tr].std(0) + 1e-8)
    return dict(table=t, tr=tr, va=va, types=types, w=w, y=y, base=base, r=y - base, aux=aux, ctx=ctx,
                starts=starts, ends=ends, dates=t.date.to_numpy(), states=z, ids=t.event_id.to_numpy())


def date_folds(dates, idx, k, seed):
    days = np.unique(dates[idx])
    rank = {d: i % k for i, d in enumerate(np.random.default_rng(seed).permutation(days))}
    return np.array([rank[d] for d in dates[idx]])


def within_type_perm(idx, types, rng):
    mapped = np.arange(len(types))
    for ty in set(types[idx]):
        m = idx[types[idx] == ty]
        mapped[m] = rng.permutation(m)
    return mapped


def effective_rank(z):
    s = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def block_bootstrap(gain, dates, w, block=10, reps=2000, seed=23):
    days, idx = np.unique(dates, return_inverse=True)
    dw = np.bincount(idx, weights=w)
    dg = np.stack([np.bincount(idx, weights=w * c) for c in gain.T], axis=1)
    start = np.random.default_rng(seed).integers(len(days), size=(reps, math.ceil(len(days) / block)))
    chosen = ((start[..., None] + np.arange(block)) % len(days)).reshape(len(start), -1)[:, :len(days)]
    draws = dg[chosen].sum(axis=1) / dw[chosen].sum(axis=1, keepdims=True)
    return np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()


# ----------------------------------------------------------------------------- reader
class Reader(nn.Module):
    def __init__(self, dim_in, d, drop, aux_dim=4, ctx_dim=4):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(dim_in, d), nn.GELU())
        self.att = nn.Linear(d, 1)
        self.head = nn.Linear(d, len(HORIZONS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.aux = nn.Linear(d, aux_dim)
        self.tp = nn.Linear(d, d)
        self.cx = nn.Sequential(nn.Linear(ctx_dim, d), nn.GELU(), nn.Linear(d, d))

    def encode(self, e, mask):
        h = self.proj(e)
        a = self.att(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        return (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)


def nce(a, b):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.T / TAU
    lab = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))


def objective_loss(model, z, r, wb, aux_target, ctx, lam_aux, lam_align, parts=False):
    g = model.head(z)
    res = (wb[:, None] * (g - r) ** 2).sum() / len(HORIZONS)
    aux = F.mse_loss(model.aux(z), aux_target) if lam_aux else z.new_zeros(())
    align = nce(model.tp(z), model.cx(ctx)) if lam_align and len(z) > 1 else z.new_zeros(())
    if parts:
        return res, aux, align
    return res + lam_aux * aux + lam_align * align


def pad_flat(emb, counts):
    n = max(counts)
    out = emb.new_zeros(len(counts), n, emb.shape[-1])
    mask = torch.zeros(len(counts), n, dtype=torch.bool, device=emb.device)
    pos = 0
    for i, c in enumerate(counts):
        out[i, :c] = emb[pos:pos + c]
        mask[i, :c] = True
        pos += c
    return out, mask


# ----------------------------------------------------------------------------- stage A
class Cached:
    def __init__(self, data, emb_name, device="cuda"):
        self.d = data
        self.x = torch.as_tensor(data["states"][emb_name]).to(device)
        self.r = torch.as_tensor(data["r"], dtype=torch.float32, device=device)
        self.w = torch.as_tensor(data["w"], dtype=torch.float32, device=device)
        self.a = torch.as_tensor(data["aux"], dtype=torch.float32, device=device)
        self.c = torch.as_tensor(data["ctx"], dtype=torch.float32, device=device)
        self.device = device

    def batch(self, docs, rng, bag=None, cap=None):
        parts = []
        for d in docs:
            ids = np.arange(self.d["starts"][d], self.d["ends"][d])
            if bag and len(ids) > 1:
                ids = rng.choice(ids, max(1, int(round(len(ids) * bag))), replace=False)
            if cap and len(ids) > cap:
                ids = rng.choice(ids, cap, replace=False)
            parts.append(ids)
        counts = [len(p) for p in parts]
        e = self.x[torch.as_tensor(np.concatenate(parts), device=self.device)].float()
        return pad_flat(e, counts)

    @torch.no_grad()
    def predict(self, model, docs, rng):
        model.eval()
        zs = []
        for s in range(0, len(docs), 16):
            e, m = self.batch(docs[s:s + 16], rng)
            zs.append(model.encode(e, m))
        z = torch.cat(zs)
        perm = within_type_perm(np.arange(len(docs)), self.d["types"][docs], rng)
        g, g_perm = model.head(z).cpu().numpy(), model.head(z[torch.as_tensor(perm, device=self.device)]).cpu().numpy()
        model.train()
        return g, g_perm, z.cpu().numpy()

    def train(self, cfg, objective, seed, tr, text_of, ckpts, evals):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        lam_aux, lam_align = OBJECTIVES[objective]
        model = Reader(self.x.shape[1], cfg["d"], DROP).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=cfg["wd"])
        out = {}
        for ep in range(1, max(ckpts) + 1):
            order = rng.permutation(tr)
            for b in np.array_split(order, max(1, len(order) // BATCH)):
                e, m = self.batch(text_of[b], rng, bag=BAG, cap=CAP)
                z = model.encode(e, m)
                bt = torch.as_tensor(b, device=self.device)
                wb = self.w[bt] / self.w[bt].sum()
                loss = objective_loss(model, z, self.r[bt], wb, self.a[torch.as_tensor(text_of[b], device=self.device)],
                                      self.c[bt], lam_aux, lam_align)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep in ckpts:
                out[ep] = {name: self.predict(model, docs, rng) for name, docs in evals.items()}
        return out, model

    def grad_ratio(self, model, docs, objective, rng):
        lam_aux, lam_align = OBJECTIVES[objective]
        e, m = self.batch(docs, rng, bag=BAG, cap=CAP)
        z = model.encode(e, m)
        bt = torch.as_tensor(docs, device=self.device)
        wb = self.w[bt] / self.w[bt].sum()
        parts = objective_loss(model, z, self.r[bt], wb, self.a[bt], self.c[bt], lam_aux or 1.0, lam_align or 1.0, parts=True)
        norms = []
        for p in parts:
            grad = torch.autograd.grad(p, model.proj[1].weight, retain_graph=True, allow_unused=True)[0]
            norms.append(0.0 if grad is None else float(grad.norm()))
        return dict(zip(("res", "aux", "align"), norms))


def stage_a(data, args, results, log):
    tr, va = data["tr"], data["va"]
    cv_path = Path(args.out_dir) / "cv_stage_a.json"
    cv_table = json.loads(cv_path.read_text()) if cv_path.exists() else {}
    folds = date_folds(data["dates"], tr, 5, 0)
    identity = np.arange(len(data["types"]))
    for emb in ("frozen", "tuned"):
        reader = Cached(data, emb)
        for _, objective in [a for a in A_ARMS if a[0] == emb]:
            arm = f"{emb}/{objective}"
            if arm not in cv_table:
                scores = {}
                for ci, cfg in enumerate(CFG_GRID):
                    acc = {ep: 0.0 for ep in CKPTS}
                    for k in range(5):
                        fit, ho = tr[folds != k], tr[folds == k]
                        out, _ = reader.train(cfg, objective, 100 + k, fit, identity, CKPTS, {"ho": ho})
                        for ep in CKPTS:
                            g = out[ep]["ho"][0]
                            acc[ep] += float((data["w"][ho][:, None] * (data["r"][ho] - g) ** 2).sum() / len(HORIZONS))
                    scores[ci] = {str(ep): v / data["w"][tr].sum() for ep, v in acc.items()}
                base_cv = float((data["w"][tr][:, None] * data["r"][tr] ** 2).sum() / len(HORIZONS) / data["w"][tr].sum())
                best = min(((ci, ep) for ci in scores for ep in CKPTS), key=lambda t: scores[t[0]][str(t[1])])
                cv_table[arm] = {"scores": scores, "baseline_cv_mse": base_cv, "best": {"cfg": CFG_GRID[best[0]], "epochs": best[1]},
                                 "best_cv_mse": scores[best[0]][str(best[1])]}
                cv_path.write_text(json.dumps(cv_table, indent=2) + "\n")
                log(f"A CV {arm}: baseline {base_cv:.4f} best {cv_table[arm]['best_cv_mse']:.4f} {cv_table[arm]['best']}")
            sel = cv_table[arm]["best"]
            for seed in range(args.a_seeds):
                for shuffled in (False, True):
                    key = ("A", arm, seed, shuffled)
                    if key in results:
                        continue
                    rng = np.random.default_rng(1000 + seed)
                    text_of = within_type_perm(tr, data["types"], rng) if shuffled else identity
                    out, model = reader.train(sel["cfg"], objective, seed, tr, text_of, (sel["epochs"],), {"val": va})
                    g, g_perm, z = out[sel["epochs"]]["val"]
                    row = {"stage": "A", "arm": arm, "seed": seed, "shuffled": shuffled, "g": g.tolist(), "g_perm": g_perm.tolist(),
                           "erank": effective_rank(z), "cfg": sel["cfg"], "epochs": sel["epochs"]}
                    if seed < 5 and not shuffled:
                        row["grad_norms"] = reader.grad_ratio(model, tr[:BATCH], objective, rng)
                    results.add(row)
            log(f"A done {arm}")
        del reader
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- stage B
class EndToEnd:
    def __init__(self, data, args, device="cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import score_fed_text_stance as base
        self.d, self.args, self.device = data, args, device
        docs = sorted(base.load_fed(args.fed_dir), key=lambda d: d["event_id"])
        self.sents = [base.sentences_of(d["text"]) for d in docs]
        counts = [len(s) for s in self.sents]
        if counts != list(data["ends"] - data["starts"]):
            raise ValueError("Sentence split differs from the cached states")
        self.tok = AutoTokenizer.from_pretrained(args.roberta)
        self.tuned = torch.load(args.tuned_weights, map_location="cpu")
        self.cls_cls = AutoModelForSequenceClassification
        self.r = torch.as_tensor(data["r"], dtype=torch.float32, device=device)
        self.w = torch.as_tensor(data["w"], dtype=torch.float32, device=device)
        self.a = torch.as_tensor(data["aux"], dtype=torch.float32, device=device)
        self.c = torch.as_tensor(data["ctx"], dtype=torch.float32, device=device)

    def fresh_encoder(self):
        from peft import LoraConfig, get_peft_model
        cls = self.cls_cls.from_pretrained(self.args.roberta, num_labels=3, ignore_mismatched_sizes=True)
        cls.load_state_dict(self.tuned)
        enc = get_peft_model(cls.roberta, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["query", "value"]))
        return enc.to(self.device)

    def embed(self, enc, sentences, grad):
        out = []
        for s in range(0, len(sentences), 128):
            t = self.tok(sentences[s:s + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
                h = enc(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1).to(h.dtype)
            out.append(((h * m).sum(1) / m.sum(1)).float())
        return torch.cat(out)

    def pooled(self, enc, reader, docs, rng, k=None, grad=False):
        sel, counts = [], []
        for d in docs:
            ss = self.sents[d]
            if k and len(ss) > k:
                ss = [ss[i] for i in rng.choice(len(ss), k, replace=False)]
            sel += ss
            counts.append(len(ss))
        if grad:
            e = self.embed(enc, sel, True)
        else:
            order = np.argsort([len(s) for s in sel])
            e_sorted = self.embed(enc, [sel[i] for i in order], False)
            e = torch.empty_like(e_sorted)
            e[torch.as_tensor(order, device=self.device)] = e_sorted
        e, m = pad_flat(e, counts)
        return reader.encode(e, m)

    def run(self, objective, seed, shuffled):
        data, args = self.d, self.args
        tr, va = data["tr"], data["va"]
        lam_aux, lam_align = OBJECTIVES[objective]
        rng = np.random.default_rng(5000 + seed)
        torch.manual_seed(seed)
        fold = date_folds(data["dates"], tr, 5, seed)  # one date-blocked fifth is held out for early stopping
        ho, fit = tr[fold == seed % 5], tr[fold != seed % 5]
        text_of = within_type_perm(fit, data["types"], rng) if shuffled else np.arange(len(data["types"]))
        enc = self.fresh_encoder()
        reader = Reader(1024, args.e2e_dim, DROP).to(self.device)
        lora = [p for p in enc.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": lora, "lr": args.lora_lr, "weight_decay": 0.01},
                                 {"params": reader.parameters(), "lr": LR, "weight_decay": 0.05}])
        wsum = float(data["w"][ho].sum())

        def holdout_mse():
            enc.eval(), reader.eval()
            with torch.no_grad():
                g = reader.head(self.pooled(enc, reader, ho, rng)).cpu().numpy()
            enc.train(), reader.train()
            return float((data["w"][ho][:, None] * (data["r"][ho] - g) ** 2).sum() / len(HORIZONS) / wsum)

        def snapshot():
            return ({n: p.detach().cpu().clone() for n, p in enc.named_parameters() if p.requires_grad},
                    {n: p.detach().cpu().clone() for n, p in reader.named_parameters()})

        best_mse = float(((data["w"][ho][:, None] * data["r"][ho] ** 2).sum() / len(HORIZONS)) / wsum)  # epoch 0 = baseline
        baseline_ho, best_epoch, best_state, stale = best_mse, 0, None, 0
        enc.train(), reader.train()
        t0 = time.time()
        for epoch in range(1, args.e2e_epochs + 1):
            order = rng.permutation(fit)
            for b in np.array_split(order, max(1, len(order) // args.e2e_batch)):
                z = self.pooled(enc, reader, text_of[b], rng, k=args.e2e_k, grad=True)
                bt = torch.as_tensor(b, device=self.device)
                wb = self.w[bt] / self.w[bt].sum()
                loss = objective_loss(reader, z, self.r[bt], wb, self.a[torch.as_tensor(text_of[b], device=self.device)],
                                      self.c[bt], lam_aux, lam_align)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora + list(reader.parameters()), 1.0)
                opt.step()
            mse = holdout_mse()
            if mse < best_mse:
                best_mse, best_epoch, best_state, stale = mse, epoch, snapshot(), 0
            else:
                stale += 1
            if stale >= args.patience:
                break
        if best_state is not None:
            with torch.no_grad():
                for n, p in enc.named_parameters():
                    if n in best_state[0]:
                        p.copy_(best_state[0][n].to(p.device))
                for n, p in reader.named_parameters():
                    p.copy_(best_state[1][n].to(p.device))
        else:  # epoch 0: baseline
            reader = Reader(1024, args.e2e_dim, DROP).to(self.device)
        enc.eval(), reader.eval()
        with torch.no_grad():
            z = torch.cat([self.pooled(enc, reader, va[s:s + 16], rng) for s in range(0, len(va), 16)])
            perm = within_type_perm(np.arange(len(va)), data["types"][va], rng)
            g = reader.head(z).cpu().numpy()
            g_perm = reader.head(z[torch.as_tensor(perm, device=self.device)]).cpu().numpy()
        del enc, reader, opt
        torch.cuda.empty_cache()
        return {"stage": "B", "arm": objective, "seed": seed, "shuffled": shuffled, "g": g.tolist(), "g_perm": g_perm.tolist(),
                "erank": effective_rank(z.cpu().numpy()), "best_epoch": best_epoch, "holdout_mse": best_mse,
                "holdout_baseline_mse": baseline_ho, "seconds": time.time() - t0}


# ----------------------------------------------------------------------------- results / summary
class Results:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.rows[(r["stage"], r["arm"], r["seed"], r["shuffled"])] = r

    def __contains__(self, key):
        return key in self.rows

    def add(self, row):
        self.rows[(row["stage"], row["arm"], row["seed"], row["shuffled"])] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def summarize(data, results):
    va = data["va"]
    w, dates = data["w"][va], data["dates"][va]
    res_va = data["r"][va]
    sd = res_va.std(0)
    summary = {}
    arms = sorted({(r["stage"], r["arm"]) for r in results.rows.values()})
    for stage, arm in arms:
        entry = {}
        for shuffled in (False, True):
            rows = [r for r in results.rows.values() if r["stage"] == stage and r["arm"] == arm and r["shuffled"] == shuffled]
            if not rows:
                continue
            g = np.mean([np.array(r["g"]) for r in rows], axis=0)
            gain = res_va ** 2 - (res_va - g) ** 2
            seed_gains = [float(np.average((res_va ** 2 - (res_va - np.array(r["g"])) ** 2).mean(1), weights=w)) for r in rows]
            cols = np.column_stack([gain, gain.mean(1)])
            ci = block_bootstrap(cols, dates, w)
            entry["shuffled" if shuffled else "real"] = {
                "seeds": len(rows), "gain_h20": float(np.average(gain[:, 0], weights=w)), "gain_h30": float(np.average(gain[:, 1], weights=w)),
                "gain_avg": float(np.average(gain.mean(1), weights=w)), "interval_10d_avg": ci[2],
                "interval_10d_h20": ci[0], "interval_10d_h30": ci[1],
                "per_seed_gain_mean": float(np.mean(seed_gains)), "per_seed_gain_sd": float(np.std(seed_gains)),
                "val_mse_baseline": float(np.average((res_va ** 2).mean(1), weights=w)),
                "erank_mean": float(np.mean([r["erank"] for r in rows])),
                "delta": float(np.mean([np.abs(np.array(r["g"]) - np.array(r["g_perm"])).mean(0) / sd for r in rows])),
                "gain_columns": gain.mean(1)}
            if stage == "B":
                entry["shuffled" if shuffled else "real"]["best_epoch_mean"] = float(np.mean([r["best_epoch"] for r in rows]))
                entry["shuffled" if shuffled else "real"]["share_epoch0"] = float(np.mean([r["best_epoch"] == 0 for r in rows]))
        if "real" in entry and "shuffled" in entry:
            paired = (entry["real"]["gain_columns"] - entry["shuffled"]["gain_columns"])[:, None]
            entry["paired_real_minus_shuffled"] = {"mean": float(np.average(paired[:, 0], weights=w)),
                                                   "interval_10d": block_bootstrap(paired, dates, w)[0]}
        for k in ("real", "shuffled"):
            if k in entry:
                entry[k].pop("gain_columns")
        grads = [r["grad_norms"] for r in results.rows.values() if r["stage"] == stage and r["arm"] == arm and r.get("grad_norms")]
        if grads:
            entry["grad_norm_mean"] = {k: float(np.mean([g[k] for g in grads])) for k in grads[0]}
        summary[f"{stage}:{arm}"] = entry
    return summary


def print_summary(summary):
    print(f"\n{'arm':26s} {'gain real':>10s} {'10d interval':>20s} {'gain shuf':>10s} {'paired':>9s} {'10d paired':>20s} {'delta':>6s} {'erank':>6s}")
    for name, e in summary.items():
        r, s, p = e.get("real"), e.get("shuffled"), e.get("paired_real_minus_shuffled")
        if not r:
            continue
        print(f"{name:26s} {r['gain_avg']:+10.4f} {np.round(r['interval_10d_avg'], 4)!s:>20s} "
              f"{(s['gain_avg'] if s else float('nan')):+10.4f} {(p['mean'] if p else float('nan')):+9.4f} "
              f"{(np.round(p['interval_10d'], 4) if p else '')!s:>20s} {r['delta']:6.3f} {r['erank_mean']:6.2f}")


def main():
    global TARGET_COLS, CKPTS, CFG_GRID, A_ARMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, help="dir with targets.csv and sentence_states.npz")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage", choices=("a", "b", "all", "final"), default="all")
    parser.add_argument("--fed-dir", default="fed_text")
    parser.add_argument("--roberta", default="models/roberta-large")
    parser.add_argument("--tuned-weights")
    parser.add_argument("--a-seeds", type=int, default=20)
    parser.add_argument("--e2e-seeds", type=int, default=12)
    parser.add_argument("--e2e-epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--e2e-batch", type=int, default=8)
    parser.add_argument("--e2e-k", type=int, default=24)
    parser.add_argument("--e2e-dim", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=2e-4)
    parser.add_argument("--deadline-hours", type=float, default=9.5)
    parser.add_argument("--target-cols", default=",".join(TARGET_COLS), help="two target columns of targets.csv, one per head")
    parser.add_argument("--ckpts", default=",".join(map(str, CKPTS)), help="Stage A epoch checkpoints")
    parser.add_argument("--d-grid", default="16,64", help="Stage A reader widths")
    parser.add_argument("--a-arms", default="", help="optional comma list of Stage A arms 'encoder/objective' (default all 8)")
    args = parser.parse_args()
    if args.a_arms:
        wanted = {tuple(a.split("/")) for a in args.a_arms.split(",")}
        A_ARMS = [a for a in A_ARMS if a in wanted]
        if len(A_ARMS) != len(wanted):
            raise ValueError("Unknown Stage A arm requested")
    TARGET_COLS = args.target_cols.split(",")
    CKPTS = tuple(int(v) for v in args.ckpts.split(","))
    CFG_GRID = [{"d": int(d), "wd": wd} for d in args.d_grid.split(",") for wd in (1e-2, 1e-1)]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = out / "state.json"
    if state.exists():
        t0 = json.loads(state.read_text())["t0"]
    else:
        t0 = time.time()
        state.write_text(json.dumps({"t0": t0}))

    def log(message):
        print(f"[{(time.time() - t0) / 3600:5.2f}h] {message}", flush=True)

    data = load_data(args.work_dir)
    results = Results(out / "results.jsonl")
    log(f"train {len(data['tr'])} val {len(data['va'])} docs; {len(results.rows)} results on disk")
    if args.stage in ("a", "all"):
        stage_a(data, args, results, log)
    if args.stage in ("b", "all"):
        runner = EndToEnd(data, args)
        for seed in range(args.e2e_seeds):
            for arm in B_ARMS:
                for shuffled in (False, True):
                    if ("B", arm, seed, shuffled) in results:
                        continue
                    if (time.time() - t0) / 3600 > args.deadline_hours - 0.15:
                        log("deadline reached; stopping before the next unit")
                        seed = args.e2e_seeds
                        break
                    row = runner.run(arm, seed, shuffled)
                    results.add(row)
                    log(f"B seed {seed} {arm} {'shuffled' if shuffled else 'real'}: best epoch {row['best_epoch']} "
                        f"holdout {row['holdout_mse']:.4f} (baseline {row['holdout_baseline_mse']:.4f}) {row['seconds']:.0f}s")
                else:
                    continue
                break
            else:
                continue
            break
    summary = summarize(data, results)
    (out / "final.json").write_text(json.dumps({
        "summary": summary, "primary_arms": PRIMARY, "test_rows_read": 0,
        "inputs_sha256": {"targets.csv": hashlib.sha256((Path(args.work_dir) / "targets.csv").read_bytes()).hexdigest(),
                          "sentence_states.npz": hashlib.sha256((Path(args.work_dir) / "sentence_states.npz").read_bytes()).hexdigest()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": {"cfg_grid": CFG_GRID, "ckpts": CKPTS, "bag": BAG, "lr": LR, "dropout": DROP, "tau": TAU,
                   "e2e": {k: getattr(args, k) for k in ("e2e_epochs", "patience", "e2e_batch", "e2e_k", "e2e_dim", "lora_lr")}}}, indent=2) + "\n")
    print_summary(summary)
    log("done")


if __name__ == "__main__":
    main()
