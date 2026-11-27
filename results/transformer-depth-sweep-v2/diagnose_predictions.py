"""Descriptive diagnostics of existing selected validation forecasts; no fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "source_run": "transformer-depth-sweep-v2",
        "cohort": "SPX-PX6-GRID5-v1 val",
        "horizons_minutes": [5, 10, 15, 20, 25, 30],
        "status": "descriptive_reanalysis_of_selected_checkpoints",
        "test_scored": False,
        "limitations": [
            "Validation selected these checkpoints; correlations are descriptive, not independent confirmation.",
            "Small prediction variance does not establish latent collapse, a bug, or absence of signal.",
            "A conditional mean or median may vary far less than realized returns even when estimated correctly.",
        ],
        "depths": {},
    }
    reference = None
    for depth in (4, 8, 12):
        source = args.private_root / f"depth{depth}" / "validation-forecasts.npz"
        with np.load(source, allow_pickle=False) as saved:
            pred, truth, times = (saved[key] for key in ("forecast", "truth", "anchor_times"))
            if pred.shape != truth.shape or truth.shape != (40548, 6):
                raise ValueError("Unexpected saved forecast population")
            if not np.isfinite(pred).all() or not np.isfinite(truth).all():
                raise ValueError("Nonfinite forecasts")
            if reference is not None:
                if not np.array_equal(truth, reference[0]) or not np.array_equal(times, reference[1]):
                    raise ValueError("Depths do not share targets and timestamps")
            else:
                reference = (truth.copy(), times.copy())
            result["depths"][str(depth)] = {
                "architecture": f"none+Transformer128x{depth}~none~none",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "rows": len(truth),
                "prediction_mean_bp": pred.mean(0).tolist(),
                "prediction_std_bp_ddof0": pred.std(0).tolist(),
                "truth_std_bp_ddof0": truth.std(0).tolist(),
                "prediction_to_truth_std_ratio": (pred.std(0) / truth.std(0)).tolist(),
                "pearson_prediction_truth": [float(np.corrcoef(pred[:, h], truth[:, h])[0, 1]) for h in range(6)],
                "mae_bp": np.abs(pred - truth).mean(0).tolist(),
                "persistence_mae_bp": np.abs(truth).mean(0).tolist(),
            }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
