import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts.colab_session_guard import SessionGuard
from scripts import colab_notebook_entry as entry


class ManualTimer:
    def __init__(self, seconds, callback):
        self.seconds, self.callback = seconds, callback
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.callback()


def fixture_guard(release=None):
    now, timers, events = [100.], [], []

    def timer_factory(seconds, callback):
        timer = ManualTimer(seconds, callback)
        timers.append(timer)
        return timer

    guard = SessionGuard(1000., 60., clock=lambda: now[0],
                         timer_factory=timer_factory,
                         release=release or (lambda: events.append('release')))
    return guard, now, timers, events


def test_setup_timeout_releases_without_ever_launching():
    guard, now, timers, events = fixture_guard()
    assert [t.seconds for t in timers] == [900., 60.]
    now[0] = 160.
    timers[1].fire()
    assert events == ['release']
    with pytest.raises(RuntimeError):
        guard.begin_experiment(lambda: events.append('stop'))


def test_launch_cancels_only_setup_deadline():
    guard, now, timers, events = fixture_guard()
    guard.begin_experiment(lambda: events.append('stop'))
    assert timers[1].cancelled and not timers[0].cancelled
    timers[1].fire()
    guard._setup_expired()  # A timer callback already queued before cancel().
    assert events == []
    now[0] = 1000.
    timers[0].fire()
    guard.release('duplicate')
    assert events == ['stop', 'release']


def test_late_launch_is_rejected_even_if_timer_has_not_run():
    guard, now, _, events = fixture_guard()
    now[0] = 161.
    with pytest.raises(RuntimeError, match='expired'):
        guard.begin_experiment(lambda: events.append('stop'))
    assert events == ['release']


def test_download_grace_cannot_extend_original_deadline():
    guard, now, timers, events = fixture_guard()
    guard.begin_experiment(lambda: events.append('stop'))
    now[0] = 990.
    guard.release_after(60)
    assert timers[-1].seconds == 10.
    timers[-1].fire()
    assert events == ['stop', 'release']


def test_deadline_cannot_be_reassigned():
    guard, _, _, _ = fixture_guard()
    with pytest.raises(AttributeError):
        guard.deadline = 2000.


def test_release_retries_are_bounded():
    attempts = []

    def release():
        attempts.append('release')
        raise RuntimeError('service unavailable')

    guard, _, timers, _ = fixture_guard(release)
    guard.release('failure')
    timers[-1].fire()
    timers[-1].fire()
    assert attempts == ['release'] * 3
    assert len(timers) == 4  # Two initial timers and two retries.


def test_release_failure_retries_without_relaunching_work():
    attempts = []

    def release():
        attempts.append('release')
        if len(attempts) == 1:
            raise RuntimeError('private details must not be printed')

    guard, _, timers, events = fixture_guard(release)
    guard.release('setup_failure')
    assert timers[-1].seconds == 15.
    timers[-1].fire()
    guard.release('duplicate')
    assert attempts == ['release', 'release']
    assert events == []


def test_release_still_attempted_if_child_cleanup_fails():
    guard, _, _, events = fixture_guard()
    guard.begin_experiment(lambda: (_ for _ in ()).throw(RuntimeError('gone')))
    guard.release('session_deadline')
    assert events == ['release']


def test_process_start_failure_still_schedules_release(tmp_path, monkeypatch):
    google, colab = ModuleType('google'), ModuleType('google.colab')
    colab.files, colab.runtime = SimpleNamespace(), SimpleNamespace()
    monkeypatch.setitem(sys.modules, 'google', google)
    monkeypatch.setitem(sys.modules, 'google.colab', colab)
    monkeypatch.setitem(sys.modules, 'psutil', SimpleNamespace())
    monkeypatch.setattr(entry.time, 'monotonic', lambda: 100.)
    monkeypatch.setattr(entry.subprocess, 'Popen',
                        lambda *a, **kw: (_ for _ in ()).throw(OSError('missing')))
    events = []
    guard = SimpleNamespace(deadline=1000.,
        begin_experiment=lambda stop: events.append('begin'),
        release_after=lambda seconds: events.append(('release_after', seconds)))
    with pytest.raises(OSError, match='missing'):
        entry.launch(tmp_path, tmp_path, 'source', 1000., {},
                     command=['missing'], session_guard=guard)
    assert events == ['begin', ('release_after', 60)]


def test_notebook_guard_is_identical_to_tested_source():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root/'notebooks/colab_guarded_session.ipynb').read_text())
    source = (root/'scripts/colab_session_guard.py').read_text()
    first_code = next(c for c in notebook['cells'] if c['cell_type'] == 'code')
    assert ''.join(first_code['source']).startswith(source)
    compile(''.join(first_code['source']), '<guard-notebook>', 'exec')
