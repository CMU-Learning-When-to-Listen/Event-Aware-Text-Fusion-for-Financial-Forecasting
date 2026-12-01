"""Arm in the FIRST notebook cell, before installs, authentication or uploads.

Uses only the standard library until it releases this notebook's own runtime.
The deadline is monotonic and immutable; rerunning setup must reuse this object.
This cannot allocate a runtime, survive kernel death, or enforce compute units.
"""
import math
import threading
import time


class SessionGuard:
    def __init__(self, deadline, setup_seconds=600, *, release=None,
                 clock=time.monotonic, timer_factory=threading.Timer):
        now = clock()
        if not math.isfinite(deadline) or deadline <= now:
            raise ValueError('Session deadline must be finite and in the future')
        if not math.isfinite(setup_seconds) or setup_seconds <= 0:
            raise ValueError('Setup timeout must be positive and finite')
        self._deadline = float(deadline)
        self.setup_deadline = min(self.deadline, now + setup_seconds)
        self._clock, self._timer_factory = clock, timer_factory
        self._release = release or self._release_own_runtime
        self._lock = threading.RLock()
        self._active = self._closed = self._releasing = False
        self._stop = None
        self._attempts = 0
        self._timers = []
        self._at(self.deadline, lambda: self.release('session_deadline'))
        self._setup_timer = self._at(self.setup_deadline, self._setup_expired)

    @property
    def deadline(self):
        return self._deadline

    @staticmethod
    def _release_own_runtime():
        from google.colab import runtime
        runtime.unassign()

    def _at(self, when, callback):
        timer = self._timer_factory(max(0, when - self._clock()), callback)
        timer.daemon = True
        self._timers.append(timer)
        timer.start()
        return timer

    def _setup_expired(self):
        self.release('setup_timeout', setup_only=True)

    def begin_experiment(self, stop):
        with self._lock:
            if self._closed or self._releasing or self._active:
                raise RuntimeError('Session guard is no longer available for launch')
            expired = self._clock() >= self.setup_deadline
            if not expired:
                self._stop = stop
                self._active = True
                self._setup_timer.cancel()
                # The absolute deadline is deliberately NOT canceled or extended.
        if expired:
            self.release('late_launch', setup_only=True)
            raise RuntimeError('Setup deadline expired; refusing to launch')

    def release_after(self, seconds=60):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Release delay must be finite and nonnegative')
        with self._lock:
            if not self._closed:
                self._at(min(self.deadline, self._clock() + seconds),
                         lambda: self.release('experiment_finished'))

    def release(self, reason, *, setup_only=False):
        with self._lock:
            if self._closed or self._releasing or (setup_only and self._active):
                return
            self._releasing = True
            self._attempts += 1
        print('GSF_SESSION_RELEASE', reason, flush=True)
        try:
            if self._stop is not None:
                try:
                    self._stop()
                except Exception:
                    print('GSF_CHILD_STOP_FAILED; releasing own runtime', flush=True)
            self._release()
        except Exception:
            # Never print exception payloads, which may include private state.
            print('GSF_RUNTIME_RELEASE_FAILED', flush=True)
            with self._lock:
                self._releasing = False
                if self._attempts < 3:
                    self._at(self._clock() + 15,
                             lambda: self.release('release_retry'))
            return
        with self._lock:
            self._closed = True
            self._releasing = False
            for timer in self._timers:
                timer.cancel()
