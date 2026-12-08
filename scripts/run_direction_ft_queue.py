#!/usr/bin/env python3
"""Unattended, resumable queue for the end-to-end direction fine-tuning study (about 8 A100 hours; hard deadline guard).

Order (every finished run writes one npz and is skipped on restart):
  0  Fed documents (train + validation only; the reserved test file is never opened) scored with the zero-shot direction labels
  1  RoBERTa-large: learning-rate grid (1e-5, 2e-5, 4e-5) on the real arm, seed 0, chosen by the training hold-out gain only;
     then seeds 0-9 for the real and the pair-broken (shuf) arm with the chosen rate, interleaved
  2  Qwen2.5-7B LoRA: learning-rate grid (5e-5, 1e-4, 2e-4), same rule; then seeds 0-4 for both arms, interleaved
No validation number is used for any choice. No new run starts after --deadline-hours.
"""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home() / "joye_fomc"
PY = str(Path.home() / "anaconda3/envs/gs-fuse/bin/python")
OUT = HOME / "out_ft"


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "queue.log", "a") as f:
        f.write(line + "\n")


def run(cmd, logfile):
    with open(logfile, "w") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONPATH": str(Path.home() / "pylibs")}).returncode


def ft(backbone, model, arm, seed, lr, out, extra, t_start, deadline):
    if Path(out).exists():
        return True
    if (time.time() - t_start) / 3600 > deadline:
        log(f"deadline reached, skip {out}")
        return False
    cmd = [PY, str(HOME / "finetune_camef_direction.py"), "--backbone", backbone, "--model", model, "--arm", arm, "--seed",
           str(seed), "--texts", str(HOME / "camef/texts.jsonl.gz"), "--targets", str(HOME / "direction_ft_targets.npz"),
           "--out", str(out), "--lr", str(lr)] + extra
    t = time.time()
    rc = run(cmd, OUT / "logs" / (Path(out).stem + ".log"))
    log(f"{Path(out).stem} rc={rc} {time.time() - t:.0f}s")
    return rc == 0


def best_gain(path):
    try:
        return float(np.load(path, allow_pickle=True)["best_gain"])
    except Exception:
        return -1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline-hours", type=float, default=9.3)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    t_start = time.time()
    log("queue start")

    # 0. Fed documents: train + validation only
    fed_gz = HOME / "fed_text/fed_trainval.jsonl.gz"
    if not fed_gz.exists():
        with gzip.open(fed_gz, "wt") as g:
            for s in ("train", "val"):
                for line in open(HOME / f"fed_text/{s}.jsonl"):
                    r = json.loads(line)
                    g.write(json.dumps({"event_id": r["event_id"], "split": s, "text": r["model_text"]}) + "\n")
    fed_out = HOME / "out_dir/fed_direction_base.npz"
    if not fed_out.exists():
        rc = run([PY, str(HOME / "label_camef_direction.py"), "--model", str(HOME / "models/Qwen2.5-7B"), "--texts", str(fed_gz),
                  "--out", str(fed_out), "--plain", "--words", "350"], OUT / "logs/fed_labels.log")
        log(f"fed labels rc={rc}")

    for bb, model, grid, extra, seeds_real, seeds_all in (
        ("roberta", str(HOME / "models/roberta-large"), (1e-5, 2e-5, 4e-5),
         ["--epochs", "6", "--max-len", "384", "--bs", "16"], 10, 10),
        ("qwen", str(HOME / "models/Qwen2.5-7B"), (5e-5, 1e-4, 2e-4),
         ["--epochs", "3", "--max-len", "256", "--bs", "8"], 5, 5),
    ):
        for lr in grid:
            ft(bb, model, "real", 0, lr, OUT / f"grid_{bb}_lr{lr}.npz", extra, t_start, args.deadline_hours)
        gains = {lr: best_gain(OUT / f"grid_{bb}_lr{lr}.npz") for lr in grid}
        chosen = max(gains, key=gains.get) if max(gains.values()) > 0 else grid[1]
        log(f"{bb} grid hold-out gains {gains} chosen lr {chosen}")
        (OUT / f"chosen_{bb}.json").write_text(json.dumps({"lr": chosen, "grid": {str(k): v for k, v in gains.items()}}))
        src = OUT / f"grid_{bb}_lr{chosen}.npz"
        dst = OUT / f"{bb}_real_s0.npz"
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
        for s in range(seeds_all):
            for arm in ("shuf", "real"):
                if arm == "real" and s == 0:
                    continue
                if arm == "real" and s >= seeds_real:
                    continue
                ft(bb, model, arm, s, chosen, OUT / f"{bb}_{arm}_s{s}.npz", extra, t_start, args.deadline_hours)
    log("queue finished")


if __name__ == "__main__":
    main()
