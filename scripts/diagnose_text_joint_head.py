#!/usr/bin/env python3
"""Text-collapse diagnostics for the compact GS-Fuse joint decoder on our volatility-premium targets (GPU box).

Scope (read before quoting). This is NOT a trained GS-Fuse checkpoint. It trains the repository's own
`model.compact_return.JointResidualHead` (text projector + joint MLP over [price context, projected text], zero-initialised
output layer) on the Fed or CAMEF residual targets, with frozen Qwen2.5-7B document embeddings as text and the
pre-release price context columns of `targets.csv` as the price input. The price baseline b[type] is frozen exactly as in
`run_fed_text_residual.py`. Train fit, validation scored once, test never read.

Arms (each `--seeds` times): `joint` (real text), `ctx_only` (text input zeroed), `joint_shuffled` (training text
permuted within event type; validation text is real). The number of epochs is chosen by date-blocked 5-fold CV on train
for each arm; nothing is selected on validation.

Diagnostics for `joint` at the chosen epoch:
  erank_text       effective rank of the 32-d projected text vector on validation (exp entropy of normalised
                   squared singular values of the centred matrix)
  delta            mean |f(real text) - f(text permuted within type)| / sd(residual) on validation (prediction divergence)
  text_to_price    ratio of the std of the text contribution to the std of the price contribution to the first joint-MLP
                   pre-activation, on validation
  grad_ratio       ratio of the RMS per-parameter loss-gradient of the text projector to that of the price columns of the
                   first joint-MLP layer, on a training batch (after the epochs; the zero-init output layer makes the
                   ratio 0/0 at step 0)
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.compact_return import JointResidualHead  # noqa: E402
import run_fed_text_residual as rr  # noqa: E402

CTX = ["ctx_p35", "ctx_p12", "ctx_d20", "ctx_clock"]
EPOCHS = (5, 10, 20, 40, 80)
BATCH, LR, WD = 32, 1e-3, 1e-2


def load(targets, emb_path, emb_key, cols):
    t = pd.read_csv(targets)
    t = t[t.split.isin(["train", "val"])].sort_values("event_id").reset_index(drop=True)
    z = np.load(emb_path)
    pos = pd.Series(np.arange(len(z["event_id"])), index=z["event_id"].astype(str)).loc[t.event_id.astype(str)].to_numpy()
    e = z[emb_key][pos].astype(np.float32)
    tr, va = np.flatnonzero(t.split == "train"), np.flatnonzero(t.split == "val")
    e = (e - e[tr].mean(0)) / (e[tr].std(0) + 1e-6)
    ctx = t[CTX].to_numpy(float)
    ctx = ((ctx - ctx[tr].mean(0)) / (ctx[tr].std(0) + 1e-8)).astype(np.float32)
    types, w = t.event_type.to_numpy(), t.weight.to_numpy(float)
    y = t[cols].to_numpy(float)
    base = np.zeros_like(y)
    for ty in set(types):
        m = tr[types[tr] == ty]
        base[types == ty] = np.average(y[m], axis=0, weights=w[m]) if len(m) else np.average(y[tr], axis=0, weights=w[tr])
    return dict(t=t, e=e, ctx=ctx, types=types, w=w, r=(y - base).astype(np.float32), tr=tr, va=va, dates=t.date.to_numpy())


def make_model(d, dev):
    return JointResidualHead(price_dim=len(CTX), text_dim=d["e"].shape[1], output_dim=d["r"].shape[1]).to(dev)


def forward(model, ctx, text, zero_text):
    return model(ctx, torch.zeros_like(text) if zero_text else text)


def train(d, fit, text_of, epochs, seed, dev, zero_text=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(d, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    e, ctx = torch.as_tensor(d["e"], device=dev), torch.as_tensor(d["ctx"], device=dev)
    r, w = torch.as_tensor(d["r"], device=dev), torch.as_tensor(d["w"], dtype=torch.float32, device=dev)
    snaps = {}
    for ep in range(1, max(epochs) + 1):
        for b in np.array_split(rng.permutation(fit), max(1, len(fit) // BATCH)):
            bt = torch.as_tensor(b, device=dev)
            tt = torch.as_tensor(text_of[b], device=dev)
            pred = forward(model, ctx[bt], e[tt], zero_text)
            wb = w[bt] / w[bt].sum()
            loss = (wb[:, None] * (pred - r[bt]) ** 2).sum() / r.shape[1]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep in epochs:
            snaps[ep] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return model, snaps


@torch.no_grad()
def predict(model, d, idx, dev, text_idx=None, zero_text=False):
    e, ctx = torch.as_tensor(d["e"], device=dev), torch.as_tensor(d["ctx"], device=dev)
    ti = idx if text_idx is None else text_idx
    return forward(model.eval(), ctx[torch.as_tensor(idx, device=dev)], e[torch.as_tensor(ti, device=dev)], zero_text).cpu().numpy()


def choose_epochs(d, arm, dev):
    tr = d["tr"]
    folds = rr.date_folds(d["dates"], tr, 5, 0)
    ident = np.arange(len(d["types"]))
    err = {ep: 0.0 for ep in EPOCHS}
    for k in range(5):
        fit, ho = tr[folds != k], tr[folds == k]
        text_of = rr.within_type_perm(fit, d["types"], np.random.default_rng(k)) if arm == "joint_shuffled" else ident
        model, snaps = train(d, fit, text_of, EPOCHS, 100 + k, dev, zero_text=arm == "ctx_only")
        for ep in EPOCHS:
            model.load_state_dict(snaps[ep])
            g = predict(model, d, ho, dev, zero_text=arm == "ctx_only")
            err[ep] += float((d["w"][ho][:, None] * (d["r"][ho] - g) ** 2).sum())
    return min(err, key=err.get), {str(k): v / d["w"][tr].sum() / d["r"].shape[1] for k, v in err.items()}


def grad_ratio(model, d, dev, rng):
    model.train()
    b = rng.choice(d["tr"], min(64, len(d["tr"])), replace=False)
    e, ctx = torch.as_tensor(d["e"][b], device=dev), torch.as_tensor(d["ctx"][b], device=dev)
    r, w = torch.as_tensor(d["r"][b], device=dev), torch.as_tensor(d["w"][b], dtype=torch.float32, device=dev)
    wb = w / w.sum()
    loss = (wb[:, None] * (model(ctx, e) - r) ** 2).sum() / r.shape[1]
    params = {"text_projector": model.text_projector[0].weight, "price_cols": model.joint_mlp[0].weight, "head_out": model.joint_mlp[-1].weight}
    grads = dict(zip(params, torch.autograd.grad(loss, list(params.values()))))
    price_g = grads["price_cols"][:, :len(CTX)]
    rms = lambda g: float(g.pow(2).mean().sqrt())
    out = {"rms_text_projector": rms(grads["text_projector"]), "rms_price_cols": rms(price_g), "rms_head_out": rms(grads["head_out"])}
    out["ratio"] = out["rms_text_projector"] / max(out["rms_price_cols"], 1e-12)
    return out


@torch.no_grad()
def contributions(model, d, dev):
    va = d["va"]
    e, ctx = torch.as_tensor(d["e"][va], device=dev), torch.as_tensor(d["ctx"][va], device=dev)
    model.eval()
    proj = model.text_projector(e)
    w1 = model.joint_mlp[0].weight
    text_part = proj @ w1[:, len(CTX):].T
    price_part = ctx @ w1[:, :len(CTX)].T
    return proj.cpu().numpy(), float(text_part.std(0).mean() / max(float(price_part.std(0).mean()), 1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--emb-key", required=True)
    p.add_argument("--target-cols", default="premium20,premium30")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cols = args.target_cols.split(",")
    d = load(args.targets, args.embeddings, args.emb_key, cols)
    tr, va, w_va, dates_va = d["tr"], d["va"], d["w"][d["va"]], d["dates"][d["va"]]
    r_va = d["r"][va]
    sd = r_va.std(0)
    ident = np.arange(len(d["types"]))
    out = {"label": args.label, "emb_key": args.emb_key, "train": int(len(tr)), "val": int(len(va)),
           "val_baseline_mse": float(np.average((r_va ** 2).mean(1), weights=w_va)), "arms": {}, "test_rows_read": 0,
           "scope": "JointResidualHead from model/compact_return.py on cached Qwen embeddings; not a trained GS-Fuse checkpoint"}
    gains = {}
    for arm in ("joint", "ctx_only", "joint_shuffled"):
        epochs, cv = choose_epochs(d, arm, dev)
        preds, diag = [], []
        for seed in range(args.seeds):
            text_of = rr.within_type_perm(tr, d["types"], np.random.default_rng(1000 + seed)) if arm == "joint_shuffled" else ident
            model, snaps = train(d, tr, text_of, (epochs,), seed, dev, zero_text=arm == "ctx_only")
            model.load_state_dict(snaps[epochs])
            preds.append(predict(model, d, va, dev, zero_text=arm == "ctx_only"))
            if arm == "joint":
                proj, ratio = contributions(model, d, dev)
                perm = rr.within_type_perm(va, d["types"], np.random.default_rng(2000 + seed))[va]
                g_perm = predict(model, d, va, dev, text_idx=perm)
                diag.append({"erank_text": rr.effective_rank(proj), "delta": (np.abs(preds[-1] - g_perm).mean(0) / sd).tolist(),
                             "text_to_price": ratio, "grad": grad_ratio(model, d, dev, np.random.default_rng(seed))})
        g = np.mean(preds, axis=0)
        gain = r_va ** 2 - (r_va - g) ** 2
        gains[arm] = gain.mean(1)
        ci = rr.block_bootstrap(np.column_stack([gain.mean(1)]), dates_va, w_va)[0]
        row = {"epochs": epochs, "cv_mse_by_epoch": cv, "gain_avg": float(np.average(gain.mean(1), weights=w_va)), "interval_10d": ci,
               "per_seed_gain_mean": float(np.mean([np.average((r_va ** 2 - (r_va - q) ** 2).mean(1), weights=w_va) for q in preds]))}
        if diag:
            row["diagnostics"] = {"erank_text_mean": float(np.mean([x["erank_text"] for x in diag])),
                                  "delta_mean": np.mean([x["delta"] for x in diag], axis=0).tolist(),
                                  "text_to_price_mean": float(np.mean([x["text_to_price"] for x in diag])),
                                  "grad_ratio_mean": float(np.mean([x["grad"]["ratio"] for x in diag])),
                                  "grad_rms_mean": {k: float(np.mean([x["grad"][k] for x in diag])) for k in diag[0]["grad"]}}
        out["arms"][arm] = row
        print(args.label, arm, json.dumps({k: row[k] for k in ("epochs", "gain_avg", "interval_10d")}), flush=True)
    for a, b in (("joint", "ctx_only"), ("joint", "joint_shuffled")):
        paired = (gains[a] - gains[b])[:, None]
        out["arms"][f"paired_{a}_minus_{b}"] = {"mean": float(np.average(paired[:, 0], weights=w_va)),
                                                 "interval_10d": rr.block_bootstrap(paired, dates_va, w_va)[0]}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"diag_{args.label}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["arms"].get("joint", {}).get("diagnostics", {}), indent=2))


if __name__ == "__main__":
    main()
