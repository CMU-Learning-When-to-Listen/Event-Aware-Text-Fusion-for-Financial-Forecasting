"""Bounded, offline train-only Qwen framing pair; never load market outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('raw-content-v1', 'model-default-v2')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def compare(raw, fixed):
    for field in ('event_ids', 'doc_offsets', 'chunk_token_counts',
                  'doc_token_counts', 'first2048_token_counts'):
        if not np.array_equal(raw[field], fixed[field]):
            raise ValueError('Unmatched content: ' + field)
    for cache, marker in ((raw, 0), (fixed, 1)):
        for content, model_input in (
                ('chunk_token_counts', 'chunk_model_input_token_counts'),
                ('first2048_token_counts', 'first2048_model_input_token_counts')):
            if not np.array_equal(cache[content] + marker, cache[model_input]):
                raise ValueError('Unexpected marker accounting')
    report = {'documents': len(raw['event_ids']), 'forecast_outcomes_opened': False,
              'limitation': 'Representation drift is not semantic or forecasting improvement.'}
    for field in ('chunk_embeddings', 'first2048_embeddings'):
        a, b = raw[field].astype(np.float64), fixed[field].astype(np.float64)
        if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Invalid paired vectors')
        for matrix in (a, b):
            if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=2e-5):
                raise ValueError('Embeddings are not unit normalized')
        cosine = np.clip(np.sum(a*b, axis=1), -1, 1)
        report[field] = {'pairs': len(cosine), 'cosine_mean': float(cosine.mean()),
                         'cosine_quantiles': np.quantile(cosine, [0, .05, .5, .95, 1]).tolist()}
        if field == 'first2048_embeddings' and len(a) > 1:
            neighbors = []
            for matrix in (a, b):
                similarity = matrix @ matrix.T
                np.fill_diagonal(similarity, -np.inf)
                neighbors.append(similarity.argmax(axis=1))
            report['prefix_nearest_neighbor_agreement'] = float(np.mean(neighbors[0] == neighbors[1]))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model-dir', 'text-dir', 'manifest', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--budget-seconds', type=float, default=3000)
    a = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit) or not 180 < a.budget_seconds <= 5400:
        p.error('Require a full source commit and a finite budget in (180, 5400]')
    if not re.fullmatch(r'[a-z0-9_-]{1,64}', a.run_id):
        p.error('Invalid run ID')
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    record = {'id': a.run_id, 'status': 'running', 'code_commit': a.code_commit,
              'policies': list(POLICIES), 'splits': ['train'], 'test_opened': False,
              'forecast_outcomes_opened': False, 'budget_seconds': a.budget_seconds,
              'wandb_state': 'offline_not_synced'}
    tracking = None

    def save():
        target = a.out/'receipt.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(record, indent=2, sort_keys=True)+'\n')
        temp.replace(target)

    save()
    try:
        from scripts.run_colab_qwen_training_cache import verify_model
        config = json.loads(a.manifest.read_text())
        if sha(a.text_dir/'train.jsonl') != config['train_jsonl_sha256']:
            raise ValueError('Training text identity mismatch')
        pinned = a.out/'model-shas.json'
        pinned.write_text(json.dumps(config['model_files_sha256'], sort_keys=True)+'\n')
        verify_model(a.model_dir, pinned)
        record.update(model_revision=config['revision'], model_files_sha256=config['model_files_sha256'],
                      train_jsonl_sha256=config['train_jsonl_sha256'],
                      encoder_sha256=sha(ROOT/'scripts/encode_fed_qwen_chunks.py'))
        import torch
        import transformers
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Require exactly one native-BF16 GPU')
        record['environment'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'transformers': transformers.__version__, 'numpy': np.__version__,
            'gpu': torch.cuda.get_device_name(0)}
        try:
            import wandb
            tracking = wandb.init(project='gs-fuse-research-reset', id=a.run_id,
                                  mode='offline', dir=str(a.out), config=record)
        except Exception as exc:
            record['wandb_state'] = 'offline_init_failed:' + type(exc).__name__
        for policy in POLICIES:
            record['stage'] = policy
            save()
            print('QWEN_ENCODING_START', policy, flush=True)
            command = [sys.executable, str(ROOT/'scripts/encode_fed_qwen_chunks.py'),
                '--model-dir', str(a.model_dir), '--text-dir', str(a.text_dir),
                '--out', str(a.out/policy), '--model-revision', config['revision'],
                '--code-commit', a.code_commit, '--splits', 'train', '--input-policy', policy,
                '--chunk-tokens', str(config['chunk_content_tokens']),
                '--batch-size', str(config['batch_size'])]
            with (a.out/(policy+'.log')).open('w') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    remaining = a.budget_seconds-(time.monotonic()-started)-60
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, remaining)
                    code = child.wait(timeout=remaining)
                except BaseException:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    raise
            if code:
                raise RuntimeError('Encoding failed: ' + policy)
            report = json.loads((a.out/policy/'aggregate.json').read_text())
            if (set(report['splits']) != {'train'} or report['input_policy'] != policy
                    or report['model_source_file_sha256'] != config['model_files_sha256']
                    or report['source_jsonl_sha256'] != {'train': config['train_jsonl_sha256']}
                    or report['code_commit'] != a.code_commit
                    or report['private_file_sha256']['train.npz'] != sha(a.out/policy/'train.npz')
                    or report['splits']['train']['tokens_lost'] != 0):
                raise ValueError('Encoded provenance mismatch')
            print('QWEN_ENCODING_COMPLETE', policy, flush=True)
        with np.load(a.out/POLICIES[0]/'train.npz', allow_pickle=False) as raw:
            with np.load(a.out/POLICIES[1]/'train.npz', allow_pickle=False) as fixed:
                comparison = compare(raw, fixed)
        (a.out/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
        record['cache_sha256'] = {policy:sha(a.out/policy/'train.npz') for policy in POLICIES}
        record['status'], record['stage'] = 'complete', 'verified_pair'
        if tracking is not None:
            tracking.log({'documents':comparison['documents'],
                          'prefix_cosine':comparison['first2048_embeddings']['cosine_mean']})
    except BaseException as exc:
        record['status'], record['error_type'] = 'failed', type(exc).__name__
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic()-started
        save()
        if tracking is not None:
            try:
                artifact = wandb.Artifact(a.run_id+'-cache', type='private-embedding-cache')
                for path in a.out.glob('*/train.npz'):
                    artifact.add_file(str(path), name=path.parent.name+'/train.npz')
                for path in [a.out/'receipt.json', a.out/'comparison.json', *a.out.glob('*/aggregate.json')]:
                    if path.is_file():artifact.add_file(str(path), name=path.relative_to(a.out).as_posix())
                tracking.log_artifact(artifact)
                tracking.finish(exit_code=0 if record['status']=='complete' else 1)
            except Exception:
                print('WANDB_OFFLINE_FINALIZATION_FAILED; durable local files retained', flush=True)
        print('QWEN_PAIR_TERMINAL', record['status'], flush=True)


if __name__ == '__main__':
    main()
