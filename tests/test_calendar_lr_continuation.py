import json
import sys
import io

import pytest
import torch

from scripts import run_calendar_lr_continuation as diagnostic
from scripts import run_calendar_optimization as original


def test_schedule_matches_original_through_25_epochs():
    n = 144244
    for examples in (1, n, 2*n, 15*n + 2048, 25*n):
        assert diagnostic.cosine_lr(examples, n) == pytest.approx(original.example_lr(examples, n))
    assert diagnostic.branch_lr('reduced', 15*n + 2048, n) == 3e-5
    assert diagnostic.branch_lr('cosine', 15*n + 2048, n) > 3e-5


def test_prefix_requires_exact_hash_identity_and_complete_epochs(tmp_path):
    from scripts.prepare_calendar_optimization_inputs import sha
    path = tmp_path / 'prefix.pt'
    identity = {'cache': 'verified', 'source': 'pinned'}
    state = dict(identity=identity, mode='prefix', epoch=15, cursor=0,
                 curves=[{'epoch': i} for i in range(1, 16)], model={}, optimizer={}, order=[],
                 generator_state=None, torch_rng_state=None, cuda_rng_states=[], best_model={},
                 best_epoch=5, updates=1065, examples=2163660)
    torch.save(state, path)
    digest = sha(path)
    status_path = tmp_path / 'status.json'
    def mark_complete():
        status_path.write_text(json.dumps({'status': 'complete', 'mode': 'prefix', 'checkpoint_sha256': sha(path)}))
    mark_complete()
    assert diagnostic.verify_prefix(path, digest, identity)['epoch'] == 15
    with pytest.raises(ValueError, match='SHA-256'):
        diagnostic.verify_prefix(path, 'bad', identity)
    with pytest.raises(ValueError, match='identity'):
        diagnostic.verify_prefix(path, digest, {'cache': 'different'})
    state['cursor'] = 1
    torch.save(state, path)
    mark_complete()
    with pytest.raises(ValueError, match='complete epoch'):
        diagnostic.verify_prefix(path, sha(path), identity)
    state['cursor'] = 0
    state['curves'].pop()
    torch.save(state, path)
    mark_complete()
    with pytest.raises(ValueError, match='curves'):
        diagnostic.verify_prefix(path, sha(path), identity)


@pytest.mark.parametrize('mode,extras', [
    ('prefix', ['--prefix-checkpoint', 'x']),
    ('cosine', []),
    ('reduced', ['--prefix-checkpoint', 'x']),
])
def test_arguments_reject_unpaired_or_unexpected_prefix(monkeypatch, tmp_path, mode, extras):
    monkeypatch.setattr(sys, 'argv', ['runner', '--cache', 'cache', '--manifest-sha256', 'b' * 64,
        '--out', str(tmp_path / 'out'), '--code-commit', 'a' * 40, '--mode', mode, '--wall-seconds', '60', *extras])
    with pytest.raises(SystemExit):
        diagnostic.parse()


def test_timeout_marks_incomplete_and_kills_worker(monkeypatch, tmp_path):
    import subprocess
    out = tmp_path / 'out'
    out.mkdir()
    class Child:
        pid = 123
        def wait(self, timeout=None):
            if timeout and timeout > 2:
                raise subprocess.TimeoutExpired('worker', timeout)
            return 0
    monkeypatch.setattr(diagnostic, 'parse', lambda: type('Args', (), {
        'worker': False, 'out': out, 'wall_seconds': 60, 'mode': 'prefix'})())
    # main rejects existing destinations before launch; simulate worker creating it.
    out.rmdir()
    def launch(*args, **kwargs):
        out.mkdir()
        return Child()
    killed = []
    monkeypatch.setattr(diagnostic.subprocess, 'Popen', launch)
    monkeypatch.setattr(diagnostic.os, 'killpg', lambda pid, sig: killed.append((pid, sig)))
    with pytest.raises(SystemExit) as exc:
        diagnostic.main()
    assert exc.value.code == 124
    assert killed
    assert json.loads((out / 'status.json').read_text())['status'] == 'wall_limit_incomplete'


def test_cpu_prefix_replay_restores_dropout_order_and_adam_state(monkeypatch):
    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.5), torch.nn.Linear(4, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    generator = torch.Generator().manual_seed(7)
    x = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 10
    def step(m, o, order):
        o.zero_grad()
        m(x[order[:4]]).square().mean().backward()
        o.step()
    step(model, opt, torch.randperm(8, generator=generator))
    order = torch.randperm(8, generator=generator)
    saved = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'order': order,
             'generator_state': generator.get_state(), 'torch_rng_state': torch.get_rng_state(),
             'cuda_rng_states': []}
    buffer = io.BytesIO()
    torch.save(saved, buffer)
    step(model, opt, order)
    expected = [p.detach().clone() for p in model.parameters()]
    expected_next_order = torch.randperm(8, generator=generator)
    restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.5), torch.nn.Linear(4, 1))
    restored_opt = torch.optim.AdamW(restored.parameters(), lr=.01)
    restored_generator = torch.Generator()
    buffer.seek(0)
    state = torch.load(buffer, weights_only=False)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda unused: None)
    diagnostic.restore_prefix(state, restored, restored_opt, restored_generator)
    step(restored, restored_opt, state['order'])
    assert all(torch.equal(actual, wanted) for actual, wanted in zip(restored.parameters(), expected))
    assert torch.equal(torch.randperm(8, generator=restored_generator), expected_next_order)


def test_worker_records_failure_without_overwriting_existing_output(monkeypatch, tmp_path):
    out = tmp_path / 'failure'
    args = type('Args', (), {'out': out, 'mode': 'prefix'})()
    def fail(_):
        raise ValueError('bad input')
    monkeypatch.setattr(diagnostic, 'do_work', fail)
    with pytest.raises(ValueError): diagnostic.worker(args)
    assert json.loads((out / 'status.json').read_text())['status'] == 'failed'
    with pytest.raises(FileExistsError): diagnostic.worker(args)
    assert json.loads((out / 'status.json').read_text())['status'] == 'failed'
