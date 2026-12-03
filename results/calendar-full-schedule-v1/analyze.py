"""Validate and summarize one epoch-25 to epoch-60 cosine continuation.

Input directories contain private checkpoints; output contains aggregate evidence only.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

PARENT_SHA = '4c4d0a32de75b8dd6d776a5bf545ee0372119383810951f5f3d5d3e259bc556c'
CACHE_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'
PARENT_COMMIT = 'a68402e7b78a1249da94c9a9996b2a077a624eec'
FIT = 144244
HORIZONS = (5, 10, 15, 20, 25, 30)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(directory):
    return {name: json.loads((directory / (name + '.json')).read_text())
            for name in ('status', 'config', 'learning-curves')}


def verify(parent, run, checkpoint_hash, parent_hash, steps):
    ps, pc, pr = parent['status'], parent['config'], parent['learning-curves']
    status, config, curves = run['status'], run['config'], run['learning-curves']
    check(parent_hash == PARENT_SHA == ps['checkpoint_sha256'], 'parent checkpoint hash mismatch')
    check(ps['status'] == 'complete' and ps['mode'] == 'cosine' and ps['epoch'] == 25 and ps['score_evaluations'] == 0, 'parent status invalid')
    check(status['status'] == 'complete' and status['mode'] == 'cosine' and status['epoch'] == 60 and status['score_evaluations'] == 0, 'epoch-60 status invalid')
    check(checkpoint_hash == status['checkpoint_sha256'], 'final checkpoint hash mismatch')
    check(status['runtime'] == ps['runtime'], 'runtime differs from parent')
    ident, lineage = config['identity'], config['continuation']
    check(lineage['protocol'] == 'calendar-full-schedule-v1' and lineage['parent_checkpoint_sha256'] == PARENT_SHA and lineage['parent_commit'] == PARENT_COMMIT and lineage['initial_epoch'] == 25 and lineage['final_epoch'] == 60, 'continuation lineage mismatch')
    check(lineage['parent_identity'] == pc['identity'], 'parent source identity mismatch')
    check(pc['identity']['code_commit'] == PARENT_COMMIT and pc['identity']['cache_manifest_sha256'] == CACHE_SHA, 'parent commit/cache mismatch')
    check(config['prefix_sha256'] == PARENT_SHA and ident['cache_manifest_sha256'] == CACHE_SHA and ident['protocol'] == 'calendar-full-schedule-v1' and ident['prefix_epochs'] == 25 and ident['end_epochs'] == 60, 'run identity mismatch')
    check(ident['code_commit'] == config['code_commit'] and bool(re.fullmatch(r'[0-9a-f]{40}', config['code_commit'])), 'continuation commit mismatch')
    check(bool(re.fullmatch(r'[0-9a-f]{64}', lineage['finish_source_sha256'])), 'finish source hash missing')
    parent_sources, run_sources = pc['identity']['sources'], ident['sources']
    check(parent_sources.keys() == run_sources.keys() and all(
        source == 'scripts/run_calendar_lr_continuation.py' or run_sources[source] == digest
        for source, digest in parent_sources.items()), 'unchanged parent source hashes differ')
    check(config['audit']['fresh_cache_sha256'] == CACHE_SHA, 'cache audit mismatch')
    check(len(pr) == 25 and len(curves) == 60 and curves[:25] == pr, 'parent curves do not match exactly')
    for i, row in enumerate(curves, 1):
        check(row['epoch'] == i and row['complete_epoch'] and row['updates'] == i * 71 and row['examples_seen'] == i * FIT, 'epoch or exposure mismatch')
        numeric = [value for value in row.values() if isinstance(value, (int, float))]
        check(all(math.isfinite(value) for value in numeric), 'nonfinite curve value')
        for fold in ('train', 'select'):
            check(all(math.isfinite(row[f'{fold}_mae_{h}m_bp']) for h in HORIZONS), 'horizon metric missing or nonfinite')
    check(pr[-1]['examples_seen'] == 3606100 and curves[-1]['examples_seen'] - pr[-1]['examples_seen'] == 5048540, 'example budget mismatch')
    check(curves[-1]['updates'] - pr[-1]['updates'] == 2485 and len(steps) == 2485, 'update budget mismatch')
    examples = 3606100
    for i, row in enumerate(steps):
        update = 1776 + i
        batch = 2048 if i % 71 < 70 else 884
        examples += batch
        check(int(row['update']) == update and int(row['epoch']) == 26 + i // 71 and int(row['batch_size']) == batch and int(row['examples_seen']) == examples, 'step exposure mismatch')
        values = [float(row[k]) for k in ('objective', 'gradient_norm_before_clip', 'learning_rate', 'step_seconds')]
        check(all(math.isfinite(v) and v >= 0 for v in values), 'nonfinite or negative optimizer value')
        progress = examples / FIT
        expected_lr = 3e-5 + .5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * min(1., (progress - 2) / 58)))
        check(math.isclose(values[2], expected_lr, rel_tol=1e-12, abs_tol=1e-15), 'cosine learning rate mismatch')
    check(examples == 8654640, 'final exposure mismatch')
    best = min(curves, key=lambda x: (x['select_mean_mae_bp'], x['epoch']))
    check(best['epoch'] == status['best_epoch'], 'selection best mismatch')
    return best


def metric_snapshot(row):
    return {'epoch': row['epoch'], 'updates': row['updates'], 'examples_seen': row['examples_seen'],
            'train_mae_bp': row['train_mean_mae_bp'], 'select_mae_bp': row['select_mean_mae_bp'],
            'train_objective': row['train_training_objective'],
            'train_horizon_mae_bp': {str(h): row[f'train_mae_{h}m_bp'] for h in HORIZONS},
            'select_horizon_mae_bp': {str(h): row[f'select_mae_{h}m_bp'] for h in HORIZONS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--baselines', type=Path, required=True, help='Fixed fit/select baselines for this cache')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    parent, run = load(args.parent_dir), load(args.run_dir)
    baseline = json.loads(args.baselines.read_text())
    check(baseline['cache_sha256'] == CACHE_SHA and baseline['horizons_minutes'] == list(HORIZONS), 'baseline cache or horizon mismatch')
    for fold, windows in [('fit', FIT), ('select', 36032)]:
        for name in ('Persistence', 'TrainMedian'):
            item = baseline['folds'][fold][name]
            check(item['windows'] == windows and math.isfinite(item['mean_mae_bp']) and len(item['horizon_mae_bp']) == 6 and all(math.isfinite(v) for v in item['horizon_mae_bp']), 'baseline metric or window count mismatch')
    with (args.run_dir / 'optimizer-steps.csv').open(newline='') as stream:
        steps = list(csv.DictReader(stream))
    parent_hash = sha(args.parent_dir / 'epoch-last.pt')
    final_hash = sha(args.run_dir / 'epoch-last.pt')
    best = verify(parent, run, final_hash, parent_hash, steps)
    curves = run['learning-curves']
    changes = {}
    for start in (25, 50, 55):
        changes[f'epoch{start}_to60'] = {key: curves[59][key] - curves[start - 1][key]
            for key in ('train_training_objective', 'train_mean_mae_bp', 'select_mean_mae_bp')}
    clipped = sum(float(row['gradient_norm_before_clip']) > 1 for row in steps)
    metrics = {'protocol': 'calendar-full-schedule-v1', 'score_evaluations': 0,
        'baselines': baseline['folds'],
        'snapshots': {str(i): metric_snapshot(curves[i - 1]) for i in (25, 50, 55, 60)},
        'selection_best': metric_snapshot(best), 'signed_changes_final_minus_start': changes,
        'continuation': {'epochs': 35, 'updates': len(steps), 'examples': 5048540,
            'clipped_updates': clipped, 'clipped_fraction': clipped / len(steps),
            'first_learning_rate': float(steps[0]['learning_rate']), 'last_learning_rate': float(steps[-1]['learning_rate'])},
        'provenance': {'parent_checkpoint_sha256': parent_hash, 'final_checkpoint_sha256': final_hash,
            'cache_manifest_sha256': CACHE_SHA, 'parent_commit': PARENT_COMMIT,
            'continuation_commit': run['config']['code_commit'],
            'parent_source_sha256': parent['config']['identity']['sources'],
            'continuation_source_sha256': run['config']['identity']['sources'],
            'finish_source_sha256': run['config']['continuation']['finish_source_sha256'],
            'input_sha256': {f'{label}-{name}': sha(directory / name) for label, directory in [('parent', args.parent_dir), ('run', args.run_dir)]
                             for name in ('status.json', 'config.json', 'learning-curves.json')} |
                            {'run-optimizer-steps.csv': sha(args.run_dir / 'optimizer-steps.csv'),
                             'baselines.json': sha(args.baselines)}},
        'limitations': ['Fit/select trajectory only; no independent forecasting result.',
            'Finite-interval movement is not a convergence certificate.',
            'Do not compare epoch 60 to the reduced-rate epoch 25 as a causal rate effect.']}
    output_names = ('metrics.json', 'learning-curves.json', 'optimizer-steps.csv', 'trajectory.png')
    args.out.mkdir(parents=True, exist_ok=True)
    check(not any((args.out / name).exists() for name in output_names), 'output already exists; choose a new output directory')
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + '\n', newline='\n')
    (args.out / 'learning-curves.json').write_text(json.dumps(curves, indent=2, sort_keys=True, allow_nan=False) + '\n', newline='\n')
    with (args.out / 'optimizer-steps.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(steps[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(steps)
    plot(curves, steps, baseline, best, args.out / 'trajectory.png')
    print(json.dumps({'best_epoch': best['epoch'], 'final_epoch': 60, 'continuation_updates': len(steps)}))


def plot(curves, steps, baseline, best, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    for ax, fold, field, title in zip(axes[:2], ('fit', 'select'), ('train_mean_mae_bp', 'select_mean_mae_bp'), ('Fit MAE', 'Selection MAE (2016–17)')):
        ax.plot([r['epoch'] for r in curves], [r[field] for r in curves], color='#377eb8', label='Cosine trajectory')
        for name, style in [('TrainMedian', ':'), ('Persistence', '--')]:
            ax.axhline(baseline['folds'][fold][name]['mean_mae_bp'], color='#777777', linestyle=style, linewidth=.8, label=name)
        ax.set(title=title, ylabel='Mean six-horizon MAE (bp)')
    axes[1].scatter([best['epoch']], [best['select_mean_mae_bp']], color='#b33c24', zorder=3, label='Selected minimum')
    axes[1].legend(fontsize=7)
    axes[2].plot([int(r['examples_seen']) / FIT for r in steps], [float(r['learning_rate']) for r in steps], color='#377eb8')
    axes[2].set(title='Cosine rate, epochs 26–60', ylabel='Learning rate')
    axes[2].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    for ax in axes:
        ax.axvline(25, color='#999999', linestyle='--', linewidth=.8)
        ax.set_xlabel('Fit epochs'); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Continued trajectory; selection is exploratory')
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__': main()
