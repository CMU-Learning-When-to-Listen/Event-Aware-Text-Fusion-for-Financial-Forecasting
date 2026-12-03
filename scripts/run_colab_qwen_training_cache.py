#!/usr/bin/env python3
"""Encode a corrected or matched raw-content train-only Qwen cache on Colab.

The notebook must independently enforce the absolute deadline and disconnect.
The manifest is a JSON object mapping every model-relative filename to SHA-256.
"""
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

STARTED = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
TRAIN_SHA = '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
RUN_IDS = {'model-default-v2': 'fed-qwen-model-default-v2-train-v1',
           'raw-content-v1': 'fed-qwen-raw-content-v1-colab-train-v1'}
PROJECT = 'gs-fuse-research-reset'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_model(folder, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, dict) or len(manifest) not in (6, 10):
        raise ValueError('Model manifest must map six or ten filenames to SHA-256')
    for name, digest in manifest.items():
        if (not isinstance(name, str) or not isinstance(digest, str)
                or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or Path(name).is_absolute() or '..' in Path(name).parts or name != Path(name).as_posix()):
            raise ValueError('Invalid model manifest entry')
        target = folder / name
        if not target.is_file() or target.is_symlink() or sha(target) != digest:
            raise ValueError('Model file missing or mismatched')
    # The encoder hashes every file under the directory: refuse unpinned extras.
    files = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if files != set(manifest):
        raise ValueError('Model directory contains unlisted or missing files')
    return manifest


def private_api(wandb):
    from wandb_gql import gql
    api = wandb.Api(timeout=30)
    entity = os.environ.get('WANDB_ENTITY') or api.default_entity
    result = api.client.execute(gql('query($name: String!, $entity: String!) { project(name: $name, entityName: $entity) { access } }'),
                                {'name': PROJECT, 'entity': entity})
    if str((result.get('project') or {}).get('access', '')).lower() != 'private':
        raise RuntimeError('Private W&B project is required')
    return entity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('model-dir', 'text-dir', 'expected-model-manifest', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--budget-seconds', type=float, required=True)
    p.add_argument('--input-policy', choices=tuple(RUN_IDS), default='model-default-v2')
    args = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', args.code_commit):
        p.error('code commit must be a full lowercase SHA-1')
    if not 180 < args.budget_seconds <= 5400:
        p.error('budget must exceed 180 and be at most 5400 seconds')
    args.out.mkdir(parents=True, exist_ok=False)
    run_id = RUN_IDS[args.input_policy]
    receipt = {'run_id': run_id, 'status': 'failed', 'stage': 'tracking',
               'model_revision': REVISION, 'code_commit': args.code_commit,
               'input_policy': args.input_policy, 'chunk_tokens': 1024, 'batch_size': 8,
               'split': 'train', 'budget_seconds': args.budget_seconds}
    run = None
    try:
        import wandb
        entity = private_api(wandb)
        run = wandb.init(entity=entity, project=PROJECT, id=run_id, resume='allow',
                         job_type='train-cache', save_code=False, config=receipt)
        receipt['run_url'] = run.url
        receipt['stage'] = 'provenance'
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != args.code_commit:
            raise ValueError('Source commit mismatch')
        receipt['model_manifest_sha256'] = sha(args.expected_model_manifest)
        receipt['model_files_sha256'] = verify_model(args.model_dir, args.expected_model_manifest)
        receipt['train_jsonl_sha256'] = sha(args.text_dir / 'train.jsonl')
        if receipt['train_jsonl_sha256'] != TRAIN_SHA:
            raise ValueError('Train input mismatch')
        encoder = ROOT / 'scripts/encode_fed_qwen_chunks.py'
        helper = ROOT / 'scripts/qwen_input_policy.py'
        receipt['encoder_sha256'] = sha(encoder)
        receipt['policy_sha256'] = sha(helper)
        import torch
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Exactly one native BF16 CUDA GPU is required')
        receipt['gpu'] = torch.cuda.get_device_name(0)
        receipt['torch'] = torch.__version__
        receipt['cuda'] = torch.version.cuda
        receipt['stage'] = 'encoding'
        print('QWEN_CACHE_ENCODING_STARTED', flush=True)
        output = args.out / 'cache'
        command = [sys.executable, str(encoder), '--model-dir', str(args.model_dir),
                   '--text-dir', str(args.text_dir), '--out', str(output), '--model-revision', REVISION,
                   '--code-commit', args.code_commit, '--input-policy', args.input_policy,
                   '--splits', 'train', '--chunk-tokens', '1024', '--batch-size', '8']
        # Reserve 120 seconds for receipt/artifact upload and notebook teardown.
        timeout = STARTED + args.budget_seconds - 120 - time.monotonic()
        if timeout <= 0:
            raise TimeoutError('Budget exhausted during setup')
        with (args.out / 'encoder.log').open('w') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise TimeoutError('Encoding exceeded budget')
        if code:
            raise RuntimeError('Encoder failed')
        report = json.loads((output / 'aggregate.json').read_text())
        if (set(report['splits']) != {'train'} or report['input_policy'] != args.input_policy
                or report['model_revision'] != REVISION or report['code_commit'] != args.code_commit
                or report['model_source_file_sha256'] != receipt['model_files_sha256']
                or report['private_file_sha256'].get('train.npz') != sha(output / 'train.npz')):
            raise ValueError('Encoded cache provenance mismatch')
        receipt['train_npz_sha256'] = sha(output / 'train.npz')
        receipt['aggregate_sha256'] = sha(output / 'aggregate.json')
        receipt['stage'] = 'cache-upload'
        artifact = wandb.Artifact(run_id + '-cache', type='private-embedding-cache',
                                  metadata={'revision': REVISION, 'code_commit': args.code_commit})
        artifact.add_file(str(output / 'train.npz'), name='train.npz')
        artifact.add_file(str(output / 'aggregate.json'), name='aggregate.json')
        uploaded = run.log_artifact(artifact, aliases=['latest'])
        uploaded.wait(timeout=60)
        receipt['cache_artifact'] = uploaded.qualified_name
        run.log({'train_documents': report['splits']['train']['docs'],
                 'train_content_tokens': report['splits']['train']['full_tokens'],
                 'tokens_lost': report['splits']['train']['tokens_lost']})
        receipt['status'] = 'complete'
        receipt['stage'] = 'finished'
    except Exception as exc:
        receipt['error_type'] = type(exc).__name__
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - STARTED
        receipt_path = args.out / 'receipt.json'
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        if run is not None:
            try:
                artifact = wandb.Artifact(run_id + '-receipt', type='receipt', metadata={'status': receipt['status']})
                artifact.add_file(str(receipt_path), name='receipt.json')
                run.log_artifact(artifact, aliases=['latest']).wait(timeout=45)
                run.summary.update(receipt)
                run.finish(exit_code=0 if receipt['status'] == 'complete' else 1)
            except Exception:
                print('QWEN_RECEIPT_UPLOAD_FAILED', flush=True)
        print('QWEN_CACHE_' + receipt['status'].upper() + ' stage=' + receipt['stage'], flush=True)
    return 0 if receipt['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
