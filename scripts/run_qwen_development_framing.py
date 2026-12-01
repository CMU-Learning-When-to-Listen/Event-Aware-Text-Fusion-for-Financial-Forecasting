"""Paired text-only encoding of reused development texts; no market outcomes."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np

from scripts.run_qwen_train_framing import compare, sha
from scripts.run_colab_qwen_training_cache import verify_model
from scripts.encode_fed_qwen_chunks import EXPECTED


def verify_report(report, policy, config, commit, output):
    if (set(report['splits']) != {'val'} or report['input_policy'] != policy
            or report['model_source_file_sha256'] != config['model_files_sha256']
            or report['source_jsonl_sha256'] != {'val': EXPECTED['val']}
            or report['code_commit'] != commit
            or report['private_file_sha256']['val.npz'] != sha(output / 'val.npz')
            or report['splits']['val']['tokens_lost'] != 0):
        raise ValueError('Development encoding identity mismatch')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model-dir', 'text-dir', 'manifest', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--budget-seconds', type=int, default=1800)
    a = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit) or not 180 <= a.budget_seconds <= 3000:
        p.error('Require immutable commit and a finite 180–3000-second budget')
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    receipt = {'run_id': 'fed-qwen-development-framing-v1', 'status': 'starting',
               'code_commit': a.code_commit, 'splits': ['val'],
               'forecast_outcomes_opened': False, 'test_opened': False,
               'role': 'Previously exposed development text; not independent confirmation'}
    def save():
        temp = a.out / 'receipt.tmp'
        temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        temp.replace(a.out / 'receipt.json')
    save()
    try:
        config = json.loads(a.manifest.read_text())
        if sha(a.text_dir / 'val.jsonl') != EXPECTED['val']:
            raise ValueError('Development text fingerprint mismatch')
        pin = a.out / 'model-files.json'
        pin.write_text(json.dumps(config['model_files_sha256'], sort_keys=True) + '\n')
        verify_model(a.model_dir, pin)
        import torch
        import transformers
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Require exactly one native-BF16 GPU')
        receipt['environment'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'transformers': transformers.__version__, 'numpy': np.__version__,
            'gpu': torch.cuda.get_device_name(0)}
        for policy in ('raw-content-v1', 'model-default-v2'):
            receipt.update(status='encoding', policy=policy)
            save()
            command = [sys.executable, '-m', 'scripts.encode_fed_qwen_chunks',
                '--model-dir', str(a.model_dir), '--text-dir', str(a.text_dir),
                '--out', str(a.out / policy), '--model-revision', config['revision'],
                '--code-commit', a.code_commit, '--splits', 'val', '--input-policy', policy,
                '--chunk-tokens', str(config['chunk_content_tokens']),
                '--batch-size', str(config['batch_size'])]
            remaining = a.budget_seconds - (time.monotonic() - start) - 30
            if remaining <= 0:
                raise TimeoutError('Encoding budget exhausted')
            with (a.out / (policy + '.log')).open('w') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    code = child.wait(timeout=remaining)
                except BaseException:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    raise
            if code:
                raise RuntimeError('Encoder failed: ' + policy)
            report = json.loads((a.out / policy / 'aggregate.json').read_text())
            verify_report(report, policy, config, a.code_commit, a.out / policy)
        with np.load(a.out / 'raw-content-v1' / 'val.npz', allow_pickle=False) as raw:
            with np.load(a.out / 'model-default-v2' / 'val.npz', allow_pickle=False) as fixed:
                paired = compare(raw, fixed)
        receipt.update(status='complete', paired=paired,
            elapsed_seconds=time.monotonic() - start,
            cache_sha256={x: sha(a.out / x / 'val.npz')
                          for x in ('raw-content-v1', 'model-default-v2')})
        save()
        print(json.dumps(receipt), flush=True)
    except BaseException as exc:
        receipt.update(status='failed', failure_type=type(exc).__name__,
                       elapsed_seconds=time.monotonic() - start)
        save()
        raise


if __name__ == '__main__':
    main()
