"""Build aggregate-only foundation and adaptation evidence from private files.

Usage: python analyze.py --foundation-dir DIR --adaptation-dir DIR --out DIR
Only the explicitly named aggregate JSON files are written. Input arrays and
release identifiers remain private.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def block_gain(base, candidate, truth, weights, instants, block):
    """Positive gain means text reduced MAE; circular contiguous date blocks."""
    dates, inverse = np.unique(instants.astype("U10"), return_inverse=True)
    errors = (np.abs(truth[:, [3, 5]] - base[:, [3, 5]]) -
              np.abs(truth[:, [3, 5]] - candidate[:, [3, 5]])).mean(axis=1)
    num = np.bincount(inverse, weights=weights * errors)
    den = np.bincount(inverse, weights=weights)
    rng = np.random.default_rng(20261128)
    samples = []
    for _ in range(2000):
        starts = rng.integers(0, len(dates), size=int(np.ceil(len(dates) / block)))
        ix = ((starts[:, None] + np.arange(block)) % len(dates)).ravel()[:len(dates)]
        samples.append(num[ix].sum() / den[ix].sum())
    return {"gain_bp": float(num.sum() / den.sum()), "date_block_length": block,
            "resamples": len(samples), "ci95_bp": np.quantile(samples, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--foundation-dir", required=True, type=Path)
    parser.add_argument("--adaptation-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    foundations = {"scope": "foundation fit/select only", "arms": {}}
    event = {"scope": "internal training-era event fit and development selection; final 149 pending",
             "event_fit_documents": 114, "event_development_documents": 57,
             "paired_interval_warning": "Selected checkpoints and reused development; exploratory intervals, no independent inference or multiplicity adjustment.",
             "arms": {}, "text_vs_metadata": {}}
    pack = np.load(a.adaptation_dir / "inputs" / "prepared.npz", allow_pickle=False)
    prepared = read(a.adaptation_dir / "inputs" / "prepared.json")
    assert sha(a.adaptation_dir / "inputs" / "prepared.npz") == prepared["prepared_npz_sha256"]
    dev = pack["dev_indices"]
    assert len(dev) == 57 and len(pack["fit_indices"]) == 114
    cached = {}
    for mode in ("joint", "detached"):
        fd = a.foundation_dir / mode
        fs, fi, fc = (read(fd / n) for n in ("status.json", "identity.json", "learning-curves.json"))
        assert sha(fd / "epoch-last.pt") == fs["checkpoint_sha256"]
        assert sha(fd / "identity.json") == fs["identity_sha256"]
        fbest = min(fc, key=lambda row: (row["select"]["median_mae_bp"], row["epoch"]))
        assert len(fc) == 60 and fbest["epoch"] == fs["best_epoch"]
        foundations["arms"][mode] = {
            "source_commit": fi["code_commit"], "dense_manifest_sha256": fi["manifest_sha256"],
            "source_sha256": fi["source_sha256"], "checkpoint_sha256": fs["checkpoint_sha256"],
            "best_epoch": fbest["epoch"], "best": {"train": fbest["train"], "select": fbest["select"]},
            "final": {"train": fc[-1]["train"], "select": fc[-1]["select"]},
            "curves": [{"epoch": x["epoch"], "updates": x["updates"],
                        "train": x["train"], "select": x["select"]} for x in fc]}
        for kind in ("metadata", "text"):
            name = mode + "-" + kind
            d = a.adaptation_dir / name
            s, i, c = (read(d / n) for n in ("status.json", "identity.json", "learning-curves.json"))
            z = np.load(d / "private-dev-predictions.npz", allow_pickle=False)
            assert s["status"] == "complete" and s["completed_epoch"] == 200
            assert not s["validation_or_test_opened"] and not i["validation_or_test_opened"]
            assert sha(d / "initial-state.pt") == s["initial_checkpoint_sha256"]
            assert sha(d / "epoch-last.pt") == s["checkpoint_sha256"]
            assert sha(d / "private-dev-predictions.npz") == s["private_prediction_sha256"]
            assert i["foundation_sha256"] == fs["checkpoint_sha256"]
            assert i["event_pack_sha256"] == sha(a.adaptation_dir / "inputs" / "prepared.npz")
            assert i["event_audit_sha256"] == sha(a.adaptation_dir / "inputs" / "prepared.json")
            for key, source in (("event_ids", "event_ids"), ("release_instants", "release_instants"),
                                ("truth", "targets_bp"), ("weights", "weights")):
                assert np.array_equal(z[key], pack[source][dev])
            assert all(np.isfinite(z[k]).all() for k in ("truth", "weights", "initial", "selected", "quantiles"))
            assert np.all(z["quantiles"][:, :, 0] <= z["quantiles"][:, :, 1])
            assert np.all(z["quantiles"][:, :, 1] <= z["quantiles"][:, :, 2])
            def score(pred):
                return float(np.average(np.abs(z["truth"][:, [3, 5]] -
                                               pred[:, [3, 5]]).mean(axis=1), weights=z["weights"]))
            best = min((x for x in c if "dev_mae_bp" in x),
                       key=lambda x: (x["dev_mae_bp"], x["epoch"]))
            assert len(c) == 201 and [x["epoch"] for x in c] == list(range(201))
            assert best["epoch"] == s["best_epoch"] and abs(score(z["selected"]) - best["dev_mae_bp"]) < 1e-12
            assert abs(score(z["initial"]) - c[0]["dev_mae_bp"]) < 1e-12
            cached[name] = {k: z[k].copy() for k in z.files}
            event["arms"][name] = {
                "source_commit": i["code_commit"], "event_pack_sha256": i["event_pack_sha256"],
                "event_audit_sha256": i["event_audit_sha256"], "dense_manifest_sha256": i["dense_manifest_sha256"],
                "foundation_checkpoint_sha256": i["foundation_sha256"], "source_sha256": i["source_sha256"],
                "initial_checkpoint_sha256": s["initial_checkpoint_sha256"],
                "initial_tensor_sha256": s["initial_tensor_sha256"], "frozen_base_tensor_sha256": s["frozen_base_tensor_sha256"],
                "checkpoint_sha256": s["checkpoint_sha256"], "prediction_sha256": s["private_prediction_sha256"],
                "initial_mae_bp": score(z["initial"]), "selected_pass": best["epoch"],
                "selected_mae_bp": score(z["selected"]), "final_mae_bp": c[-1]["dev_mae_bp"],
                "updates": c[-1]["updates"], "events_seen": c[-1]["events_seen"],
                "replay_seen": c[-1]["replay_seen"], "selected_replay_max_delta_bp": s["selected_replay_max_delta_bp"],
                "curve": [{k: x[k] for k in ("epoch", "updates", "train_mae_bp", "dev_mae_bp") if k in x}
                          for x in c if "dev_mae_bp" in x]}
        meta, text = cached[mode + "-metadata"], cached[mode + "-text"]
        for key in ("event_ids", "release_instants", "truth", "weights", "initial"):
            assert np.array_equal(meta[key], text[key])
        ma, ta = event["arms"][mode + "-metadata"], event["arms"][mode + "-text"]
        for key in ("initial_checkpoint_sha256", "initial_tensor_sha256", "frozen_base_tensor_sha256"):
            assert ma[key] == ta[key]
        event["text_vs_metadata"][mode] = {
            str(b): block_gain(meta["selected"], text["selected"], meta["truth"], meta["weights"],
                               meta["release_instants"], b) for b in (5, 10)}
    a.out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("foundation-aggregates.json", foundations), ("event-selection-aggregates.json", event)):
        (a.out / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
