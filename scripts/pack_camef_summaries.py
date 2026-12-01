#!/usr/bin/env python3
"""Pack the CAMEF `full_summary` texts of the train/validation events in `targets.csv` into one gzip JSONL.

Test events are not in `targets.csv`, so they are never read. The output contains source text and must not be
committed; it is only copied to the GPU box.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--event-dir", required=True, help="GS-FUSE/data/event")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ev = pd.read_csv(args.targets)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for r in ev.itertuples():
            t, d = r.event_id.split("_")
            text = (Path(args.event_dir) / t / f"{d}.txt" / f"{d}.txt_full_summary.txt").read_text(errors="ignore").strip()
            f.write(json.dumps({"event_id": r.event_id, "split": r.split, "text": text}) + "\n")
    print(len(ev), "events;", "sha256", hashlib.sha256(Path(args.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
