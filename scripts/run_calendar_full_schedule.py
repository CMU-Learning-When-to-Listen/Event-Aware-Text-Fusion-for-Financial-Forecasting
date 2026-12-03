#!/usr/bin/env python3
"""Continue the verified epoch-25 cosine checkpoint through epoch 60, fit/select only."""
from __future__ import annotations
import time
STARTED = time.monotonic()
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PARENT_COMMIT = 'a68402e7b78a1249da94c9a9996b2a077a624eec'
PARENT_SHA = '4c4d0a32de75b8dd6d776a5bf545ee0372119383810951f5f3d5d3e259bc556c'
CACHE_SHA = '5ff111fd1a6e2cb5b75222d3d7f76a344dbd933f7101b0a50da6330a1efc41f4'


def parent_identity():
    """Match the actual frozen parent source, not this modified continuation runner."""
    from scripts import run_calendar_lr_continuation as runner
    parent_source = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                         PARENT_COMMIT + ':scripts/run_calendar_lr_continuation.py'])
    ident = runner.identity(CACHE_SHA)
    ident['sources']['scripts/run_calendar_lr_continuation.py'] = hashlib.sha256(parent_source).hexdigest()
    ident['code_commit'] = PARENT_COMMIT
    return ident


def verify_parent(path, expected_sha):
    import torch
    from scripts import prepare_calendar_optimization_inputs as cache
    from scripts import run_calendar_optimization as base
    if expected_sha != PARENT_SHA or cache.sha(path) != PARENT_SHA:
        raise ValueError('epoch-25 parent checkpoint SHA mismatch')
    status = json.loads((path.parent / 'status.json').read_text())
    if (status.get('status') != 'complete' or status.get('mode') != 'cosine' or
            status.get('epoch') != 25 or status.get('checkpoint_sha256') != PARENT_SHA):
        raise ValueError('epoch-25 cosine completion record mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('identity') != parent_identity() or state.get('mode') != 'cosine':
        raise ValueError('parent identity, model/data source, or mode mismatch')
    if state.get('epoch') != 25 or state.get('cursor') != 0:
        raise ValueError('parent is not a complete epoch-25 checkpoint')
    curves = state.get('curves', [])
    if (len(curves) != 25 or any(r.get('epoch') != i or not r.get('complete_epoch')
                                 for i, r in enumerate(curves, 1))):
        raise ValueError('parent epoch curves incomplete')
    required = ('model', 'optimizer', 'order', 'generator_state', 'torch_rng_state',
                'cuda_rng_states', 'best_model', 'best_epoch', 'updates', 'examples', 'parent_prefix_sha256')
    if any(k not in state for k in required) or state['best_epoch'] != base.select_checkpoint(curves):
        raise ValueError('parent continuation or selection state inconsistent')
    return state


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--parent-checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--wall-seconds', type=int, required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', a.code_commit): p.error('code commit must be a full lowercase Git SHA')
    if not 60 <= a.wall_seconds <= 28800: p.error('wall limit must be between 60 and 28800 seconds')
    return a


def worker(a):
    # Create exclusively: no implicit resume and never overwrite an earlier attempt.
    a.out.mkdir(parents=True, exist_ok=False)
    from scripts import run_calendar_lr_continuation as runner
    runner.write_json(a.out / 'status.json', {'status': 'running', 'mode': 'full-schedule'})
    try:
        from scripts import prepare_calendar_optimization_inputs as cache
        a.manifest_sha256 = CACHE_SHA
        a.prefix_checkpoint = a.parent_checkpoint
        a.prefix_sha256 = PARENT_SHA
        a.mode = 'cosine'
        lineage = {'protocol': 'calendar-full-schedule-v1', 'parent_checkpoint_sha256': PARENT_SHA,
                   'parent_commit': PARENT_COMMIT, 'parent_identity': parent_identity(),
                   'finish_source_sha256': cache.sha(Path(__file__)), 'initial_epoch': 25, 'final_epoch': 60}
        runner.do_work(a, continuation={'lineage': lineage, 'verify': verify_parent})
    except Exception as exc:
        runner.write_json(a.out / 'status.json', {'status': 'failed', 'mode': 'full-schedule',
                          'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def main():
    a = parse()
    if a.worker: worker(a); return
    if a.out.exists(): raise FileExistsError(a.out)
    remaining = a.wall_seconds - (time.monotonic() - STARTED) - 5
    if remaining <= 0: raise TimeoutError('budget exhausted before worker start')
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker'], start_new_session=True)
    try:
        code = child.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try: child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
        if a.out.is_dir():
            (a.out / 'status.json').write_text(json.dumps({'status': 'wall_limit_incomplete', 'mode': 'full-schedule'}) + '\n')
        raise SystemExit(124)
    if code:
        status = a.out / 'status.json'
        if a.out.is_dir() and (not status.exists() or json.loads(status.read_text()).get('status') == 'running'):
            status.write_text(json.dumps({'status': 'failed', 'mode': 'full-schedule', 'worker_exit_code': code}) + '\n')
        raise SystemExit(code)


if __name__ == '__main__': main()
