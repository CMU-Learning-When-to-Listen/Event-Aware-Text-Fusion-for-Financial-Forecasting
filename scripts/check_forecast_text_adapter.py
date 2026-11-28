"""Bounded CPU interaction fit for future-token readers; no market inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from model.forecast_text_adapter import ForecastJointMLP, PriceQueryTextResidual


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    p = torch.tensor([-1., -1., 1., 1.])
    text_sign = torch.tensor([-1., 1., -1., 1.])
    queries = torch.zeros(4, 6, 128)
    queries[:, :, 0] = p[:, None]
    queries[:, :, 1] = torch.linspace(-.5, .5, 6)
    chunks = torch.zeros(4, 2, 8)
    chunks[:, :, 0] = text_sign[:, None] * torch.tensor([1., 2.])
    available = torch.ones(4, 2, dtype=torch.bool)
    order = torch.arange(2).expand(4, -1).float()
    age = torch.zeros(4, 2)
    truth = (p * text_sign)[:, None].expand(-1, 6)
    readers = {'joint_mlp': ForecastJointMLP(text_dim=8),
               'cross_attention': PriceQueryTextResidual(text_dim=8, dropout=0)}
    started, results = time.perf_counter(), {}
    for name, reader in readers.items():
        opt = torch.optim.AdamW(reader.parameters(), lr=.005, weight_decay=0)
        trace = []
        for step in range(args.max_steps + 1):
            reader.eval()
            prediction = (reader(queries, chunks.mean(1)) if name == 'joint_mlp'
                          else reader(queries, chunks, available, order, age))
            loss = (prediction - truth).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite interaction objective')
            if step % 10 == 0 or loss < .001 or step == args.max_steps:
                trace.append({'updates': step, 'mse': float(loss.detach())})
            if loss < .001 or step == args.max_steps:
                break
            reader.train()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        results[name] = {'updates': step, 'final_mse': float(loss.detach()),
            'passed': bool(loss < .001), 'parameters': sum(p.numel() for p in reader.parameters()), 'trace': trace}
        torch.save(reader.state_dict(), args.out / (name + '.pt'))
    files = ['scripts/check_forecast_text_adapter.py', 'model/forecast_text_adapter.py', 'model/compact_return.py']
    result = {'code_commit': args.code_commit, 'source_sha256': {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files},
        'settings': {'max_steps': args.max_steps, 'lr': .005, 'weight_decay': 0,
            'dropout': 0, 'threads': 4, 'device': 'cpu', 'precision': 'FP32', 'seed': 0},
        'price_query_shape': list(queries.shape), 'synthetic_text_shape': list(chunks.shape),
        'question': 'Can each joint reader fit balanced price-sign times text-sign interaction?',
        'analytic_additive_best_mse': 1., 'results': results,
        'runtime_seconds': time.perf_counter() - started,
        'limitations': ['Four synthetic cases; no market data, generalization, production convergence or text-value result.',
                        'Text dimension8 only for synthetic fixture; production cache dimension1024 is checked separately.',
                        'Backbone not loaded or updated; production fold/cutoff parity remains mandatory.']}
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: {x: v[x] for x in ['updates', 'final_mse', 'passed']} for k, v in results.items()}))
    if not all(v['passed'] for v in results.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    parser.add_argument('--max-steps', type=int, default=500)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 1000:
        parser.error('Diagnostic budget must be between1 and1000 steps')
    run(args)
