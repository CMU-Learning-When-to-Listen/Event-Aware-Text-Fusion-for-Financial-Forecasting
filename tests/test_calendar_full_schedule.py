import hashlib
import json
import subprocess

import pytest
import torch

from scripts import run_calendar_full_schedule as finish
from scripts import run_calendar_lr_continuation as original


def test_parent_identity_uses_frozen_runner_not_edited_runner():
    ident = finish.parent_identity()
    source = subprocess.check_output(['git', '-C', str(finish.ROOT), 'show',
        finish.PARENT_COMMIT + ':scripts/run_calendar_lr_continuation.py'])
    assert ident['sources']['scripts/run_calendar_lr_continuation.py'] == hashlib.sha256(source).hexdigest()
    assert ident['code_commit'] == finish.PARENT_COMMIT
    assert ident['cache_manifest_sha256'] == finish.CACHE_SHA
    # The old source's identity must not be silently replaced by the changed runner.
    assert ident['sources']['scripts/run_calendar_lr_continuation.py'] != original.identity(finish.CACHE_SHA)['sources']['scripts/run_calendar_lr_continuation.py']


def test_parent_requires_exact_complete_cosine_checkpoint(monkeypatch, tmp_path):
    from scripts.prepare_calendar_optimization_inputs import sha
    path = tmp_path / 'epoch-last.pt'
    ident = {'fixed': 'identity'}
    curves = [{'epoch': i, 'complete_epoch': True, 'select_mean_mae_bp': 30 - i} for i in range(1, 26)]
    state = dict(identity=ident, mode='cosine', epoch=25, cursor=0, curves=curves,
        model={}, optimizer={}, order=[], generator_state=None, torch_rng_state=None,
        cuda_rng_states=[], best_model={}, best_epoch=25, updates=1775, examples=3606100,
        parent_prefix_sha256='prefix')
    def write():
        torch.save(state, path)
        digest = sha(path)
        monkeypatch.setattr(finish, 'PARENT_SHA', digest)
        (tmp_path / 'status.json').write_text(json.dumps({'status': 'complete', 'mode': 'cosine',
            'epoch': 25, 'checkpoint_sha256': digest}))
        return digest
    monkeypatch.setattr(finish, 'parent_identity', lambda: ident)
    digest = write()
    assert finish.verify_parent(path, digest)['best_epoch'] == 25
    with pytest.raises(ValueError, match='SHA mismatch'): finish.verify_parent(path, 'bad')
    state['mode'] = 'reduced'; digest = write()
    with pytest.raises(ValueError, match='identity'): finish.verify_parent(path, digest)
    state['mode'] = 'cosine'; state['cursor'] = 1; digest = write()
    with pytest.raises(ValueError, match='complete epoch'): finish.verify_parent(path, digest)
    state['cursor'] = 0; state['best_epoch'] = 24; digest = write()
    with pytest.raises(ValueError, match='selection state'): finish.verify_parent(path, digest)
