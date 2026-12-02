#!/usr/bin/env python3
"""Event-level text descriptors of CAMEF events from cached sentence states (GPU box output, CPU here). No price read.

Input: `sentence_states.npz` written by `camefresid_cache.py` (frozen RoBERTa-large sentence embeddings, stance-tuned
stance probabilities per sentence: columns 0 dovish, 1 hawkish, 2 neutral; label order assumed as in
`score_fed_text_stance.py`) for ALL train/validation events of `CAMEF-C1DS-NEXTRV-v1` (weekend/holiday events included).
Output CSV (one row per event): event_id, tone (mean hawkish - dovish probability over sentences), abs_tone, neutral
(mean neutral probability), novelty (1 - cosine of the document-mean frozen embedding to the previous event of the same
type; first event of a type gets the type mean), n_sentences.
"""

import argparse

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", required=True)
    p.add_argument("--targets", required=True, help="CSV with event_id, event_type, date (train/val events)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    z = np.load(args.states)
    ids = z["event_id"].astype(str)
    owner = z["owner"]
    n = len(ids)
    starts, ends = np.searchsorted(owner, np.arange(n)), np.searchsorted(owner, np.arange(n), side="right")
    probs = z["probs"]
    fe = z["frozen"].astype(np.float32)
    doc = np.stack([fe[s:e].mean(0) for s, e in zip(starts, ends)])
    doc /= np.linalg.norm(doc, axis=1, keepdims=True)
    tone = np.array([(probs[s:e, 1] - probs[s:e, 0]).mean() for s, e in zip(starts, ends)])
    neutral = np.array([probs[s:e, 2].mean() for s, e in zip(starts, ends)])
    t = pd.read_csv(args.targets, usecols=["event_id", "event_type", "date"], parse_dates=["date"]).drop_duplicates("event_id")
    meta = t.set_index("event_id").loc[ids]
    nov = np.full(n, np.nan)
    for ty in meta.event_type.unique():
        idx = np.flatnonzero(meta.event_type.to_numpy() == ty)
        idx = idx[np.argsort(meta.date.to_numpy()[idx], kind="stable")]
        for a, b in zip(idx[:-1], idx[1:]):
            nov[b] = 1 - float(doc[a] @ doc[b])
        nov[idx[0]] = np.nanmean(nov[idx[1:]]) if len(idx) > 1 else np.nan
    nov = np.where(np.isnan(nov), np.nanmean(nov), nov)
    pd.DataFrame({"event_id": ids, "tone": tone, "abs_tone": np.abs(tone), "neutral": neutral, "novelty": nov,
                  "n_sentences": ends - starts}).to_csv(args.out, index=False)
    print(f"{n} events written")


if __name__ == "__main__":
    main()
