"""Bounded diagnostic fits; these are not market forecasting evaluations."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from model.compact_return import JointResidualHead
from model.prediction_token_transformer import PredictionTokenTransformer


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fit(name, model, inputs, target, out, max_steps, max_seconds, tolerance, probe=None):
    out.mkdir(exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=8)
    baseline = float(target.square().mean())
    start, rows = time.monotonic(), []
    first_gradients = None
    reason = "max_steps"
    for step in range(max_steps + 1):
        if step:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = (model(*inputs) - target).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            if first_gradients is None:
                first_gradients = {k: float(v.grad.norm()) for k, v in model.named_parameters()
                                   if v.grad is not None}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        if step % 50 == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                prediction = model(*inputs)
                mse = float((prediction - target).square().mean())
            rows.append({"update": step, "train_mse": mse, "fraction_of_zero_predictor_mse": mse / baseline,
                         "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.monotonic() - start})
            (out / "curve.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(json.dumps({"case": name, **rows[-1]}), flush=True)
            scheduler.step(mse)
            if mse / baseline < tolerance:
                reason = "declared_training_tolerance"
                break
            if time.monotonic() - start > max_seconds:
                reason = "time_cap"
                break
    model.eval()
    with torch.no_grad():
        prediction = model(*inputs)
        altered = list(inputs)
        altered[0] = torch.zeros_like(altered[0])
        delta = float((model(*altered) - prediction).abs().mean())
        probe_metrics = None
        if probe is not None:
            px, py = probe
            probe_metrics = {"mse": float((model(*px) - py).square().mean()),
                             "zero_mse": float(py.square().mean())}
    torch.save(model.state_dict(), out / "diagnostic-weights.pt")
    result = {"case": name, "status": "passed" if reason == "declared_training_tolerance" else "budget_limited",
              "stop_reason": reason, "updates": step, "rows": len(target), "zero_predictor_mse": baseline,
              "last": rows[-1], "training_tolerance_fraction": tolerance,
              "first_backward_parameter_gradient_norms": first_gradients,
              "mean_absolute_prediction_change_with_first_input_zeroed": delta,
              "synthetic_unseen_probe": probe_metrics,
              "checkpoint_sha256": fingerprint(out / "diagnostic-weights.pt")}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--training-tensors", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--code-commit", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--cases", nargs="+", default=["real64", "synthetic_price", "joint_interaction"])
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--case-seconds", type=int, default=900)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    if a.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Request exactly one GPU")
    torch.manual_seed(20261127)
    device = torch.device(a.device)
    results = []
    source_hash = None
    for name in a.cases:
        if name == "real64":
            if a.training_tensors is None:
                raise ValueError("Real-window diagnostic requires frozen training tensors")
            source_hash = fingerprint(a.training_tensors)
            with np.load(a.training_tensors, allow_pickle=False) as z:
                if z["x"].shape != (204694, 4, 35) or z["y"].shape != (204694, 6):
                    raise ValueError("Wrong training tensor population")
                ix = np.linspace(0, len(z["x"]) - 1, 64, dtype=int)
                x, t, y = [torch.as_tensor(z[k][ix], device=device) for k in ("x", "t", "y")]
            model = PredictionTokenTransformer(dropout=0).to(device)
            result = fit(name, model, (x, t), y, a.out / name, a.max_steps, a.case_seconds, .001)
            result["training_indices"] = ix.tolist()
            result["purpose"] = "Interpolate 64 original train windows; no generalization claim"
        elif name == "synthetic_price":
            x = torch.randn(512, 4, 35, device=device) * .4
            t = torch.arange(-175., 0., 5., device=device).expand(len(x), -1)
            signal = x[:, 0].mean(-1) + .5 * x[:, 1].mean(-1)
            y = signal[:, None] * torch.arange(1., 7., device=device)[None, :]
            model = PredictionTokenTransformer(dropout=0).to(device)
            result = fit(name, model, (x[:256], t[:256]), y[:256], a.out / name,
                         a.max_steps, a.case_seconds, .01, probe=((x[256:], t[256:]), y[256:]))
            result["purpose"] = "Known history-only synthetic target; fresh synthetic inputs report transfer"
        elif name == "joint_interaction":
            px, tx = torch.zeros(4, 64, device=device), torch.zeros(4, 128, device=device)
            px[:, 0] = torch.tensor([-1., -1., 1., 1.], device=device)
            tx[:, 0] = torch.tensor([-1., 1., -1., 1.], device=device)
            y = (px[:, :1] * tx[:, :1]).expand(-1, 6)
            model = JointResidualHead(64, 128, 6).to(device)
            result = fit(name, model, (px, tx), y, a.out / name, a.max_steps, a.case_seconds, .001)
            result["purpose"] = "Balanced four-case interaction; any additive f(price)+g(text) has minimum MSE1"
        else:
            raise ValueError(f"Unknown case {name}")
        results.append(result)
    summary = {"id": "research-trainability-v1", "code_commit": a.code_commit,
               "status": "completed", "all_training_tolerances_met": all(r["status"] == "passed" for r in results),
               "source_training_tensors_sha256": source_hash, "cases": results,
               "test_scored": False, "market_validation_scored": False,
               "configuration": {"precision": "FP32", "dropout": 0, "weight_decay": 0,
                                 "optimizer": "AdamW", "initial_lr": .001, "loss": "MSE",
                                 "max_steps_each": a.max_steps, "seconds_cap_each": a.case_seconds},
               "limitations": ["Diagnostic recipe intentionally differs from production training.",
                               "Fit tolerance is a debugging criterion, not forecasting evidence.",
                               "Original train windows are reused to diagnose original implementation; calendar audit is separate."]}
    (a.out / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("TRAINABILITY_DIAGNOSTICS_FINISHED", flush=True)


if __name__ == "__main__":
    main()
