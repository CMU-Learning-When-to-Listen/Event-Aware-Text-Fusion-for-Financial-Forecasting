"""Notebook-side supervisor; call launch(work, source, code_commit, deadline, env).

`deadline` is an existing monotonic session deadline, never reset on retry.
Only descendants of this experiment process and its own Colab runtime are stopped.
"""
from pathlib import Path
import subprocess
import threading
import time
import os
import signal
import sys


def launch(work, source, code_commit, deadline, env, command=None, archive_name='aggregate-evidence.zip',
           session_guard=None):
    import psutil
    from google.colab import files, runtime
    work, source = Path(work), Path(source)
    if session_guard is not None and deadline != session_guard.deadline:
        raise ValueError('Launch must reuse the original session deadline')
    remaining = deadline-time.monotonic()
    if remaining <= 600:
        if session_guard is not None:
            session_guard.release('insufficient_launch_time')
        raise RuntimeError('Insufficient remaining authorized session time')
    holder = {}
    finished = threading.Event()

    def stop_experiment():
        process = holder.get('process')
        if process is not None and process.poll() is None:
            try:
                root = psutil.Process(process.pid)
                descendants = root.children(recursive=True)
                # Capture all descendants before killing any parent/session leader.
                for child in reversed(descendants):
                    try: child.kill()
                    except psutil.NoSuchProcess: pass
                root.kill()
            except psutil.NoSuchProcess:
                pass

    def watchdog():
        if finished.wait(max(0, deadline-time.monotonic()-90)):
            return
        print('GSF_NOTEBOOK_HARD_DEADLINE: stopping only experiment descendants', flush=True)
        stop_experiment()
        # A second independent attempt covers blocking notebook output/teardown.
        if not finished.wait(75):
            runtime.unassign()

    if session_guard is not None:
        session_guard.begin_experiment(stop_experiment)
    else:
        # Compatibility for older notebooks; this cannot protect their setup.
        threading.Thread(target=watchdog, daemon=True).start()
    if command is None:
        command = [str(work/'venv/bin/python'),
        str(source/'scripts/run_colab_price_session.py'), '--work',str(work),
        '--input-zip','/content/colab-train-input-v1.zip',
        '--code-commit',code_commit,'--budget-seconds',str(remaining)]
    try:
        process = subprocess.Popen(command,
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True)
        holder['process'] = process
        for line in process.stdout:
            print(line.replace(env['WANDB_API_KEY'],'[REDACTED]'), end='', flush=True)
        code = process.wait()
        print('GSF_SESSION_PROCESS_RETURN', code, flush=True)
        archive = work/archive_name
        if archive.exists():
            files.download(str(archive))
        return code
    except BaseException:
        stop_experiment()
        raise
    finally:
        # files.download uses notebook comm messages, which need the cell to
        # return before serving bytes. Leave a bounded transfer window and also
        # release the GPU on failed jobs, even without a terminal marker.
        def teardown():
            try:
                runtime.unassign()
                finished.set()
            except Exception:
                print('GSF_DEFERRED_TEARDOWN_FAILED; deadline watchdog remains active', flush=True)
        if session_guard is not None:
            session_guard.release_after(60)
        else:
            delay = max(0, min(60, deadline-time.monotonic()-15))
            release = threading.Timer(delay, teardown)
            release.daemon = True
            release.start()
