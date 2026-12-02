#!/usr/bin/env python3
"""Confirmation queue for the direction fine-tuning study (docs/experiments/DIRECTION_FT_CONFIRM_PREREG.md).

RoBERTa-large, learning rate 1e-5 (chosen on the training hold-out in the first study), seeds 0-4, three arms per seed:
  mreal   masked text (dates and numbers removed), real pairing, hold-out early stopping (+ last-step predictions saved)
  mshuf   masked text, pairing broken within event type, last-step predictions are the control (+ early-stopped saved)
  ushuf   unmasked text, pairing broken, last-step predictions are the control for the first study's real arm
Resumable; every finished run is one npz in out_ft_confirm. No new run starts after --deadline-hours.
"""

import argparse
import subprocess
import time
from pathlib import Path

HOME = Path.home() / "joye_fomc"
PY = str(Path.home() / "anaconda3/envs/gs-fuse/bin/python")
OUT = HOME / "out_ft_confirm"
MODEL = str(HOME / "models/roberta-large")


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT / "queue.log", "a") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline-hours", type=float, default=3.2)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    log("confirm queue start")
    for s in range(args.seeds):
        for name, arm, masked in (("mreal", "real", True), ("mshuf", "shuf", True), ("ushuf", "shuf", False)):
            out = OUT / f"{name}_s{s}.npz"
            if out.exists():
                continue
            if (time.time() - t_start) / 3600 > args.deadline_hours:
                log(f"deadline reached, skip {out.name}")
                continue
            cmd = [PY, str(HOME / "finetune_camef_direction.py"), "--backbone", "roberta", "--model", MODEL, "--arm", arm,
                   "--seed", str(s), "--texts", str(HOME / "camef/texts.jsonl.gz"), "--targets",
                   str(HOME / "direction_ft_targets.npz"), "--out", str(out), "--lr", "1e-5", "--epochs", "6",
                   "--max-len", "384", "--bs", "16", "--save-final", "--save-steps", "815,978"] + (["--mask"] if masked else [])
            t = time.time()
            with open(OUT / "logs" / f"{name}_s{s}.log", "w") as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                    env={**__import__("os").environ, "PYTHONPATH": str(Path.home() / "pylibs")}).returncode
            log(f"{name}_s{s} rc={rc} {time.time() - t:.0f}s")
    log("confirm queue finished")


if __name__ == "__main__":
    main()
