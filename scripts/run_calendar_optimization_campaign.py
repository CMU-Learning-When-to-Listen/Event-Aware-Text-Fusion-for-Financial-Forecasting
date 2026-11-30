#!/usr/bin/env python3
"""Run the seven fixed fresh-cache recipes under one wall-clock budget.

Keep --out on durable mounted storage. No SCORE evaluation is performed here.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PROCESS_STARTED = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_calendar_optimization as screen
from scripts import run_calendar_optimization_fresh as fresh


def run_id(campaign, recipe):
    return hashlib.sha256((campaign + '\0' + recipe).encode()).hexdigest()[:24]


class WandbObserver:
    def __init__(self, campaign, recipe, metadata):
        import wandb
        # Fail closed before initialization or upload if the destination is not private.
        from wandb_gql import gql
        api = wandb.Api()
        entity = os.environ.get('WANDB_ENTITY') or api.default_entity
        project = os.environ.get('WANDB_PROJECT', 'gs-fuse')
        result = api.client.execute(gql('query($name: String!, $entity: String!) { project(name: $name, entityName: $entity) { access } }'),
                                    {'name': project, 'entity': entity})
        if str((result.get('project') or {}).get('access', '')).lower() != 'private':
            raise RuntimeError('W&B project must already exist and be private')
        self.wandb = wandb
        self.metadata = metadata
        self.last_upload = 0.
        self.run = wandb.init(project=project, entity=entity, save_code=False,
                              id=run_id(campaign, recipe), resume='allow',
                              name=recipe, group=campaign, config=metadata)

    def configure(self, config):
        # Explicit allowlist avoids environment values and private paths.
        keys = ('run_id', 'recipe', 'clock', 'cohort_id', 'code_commit', 'source_sha256',
                'price_sha256', 'architecture', 'settings', 'precision', 'objective',
                'objective_definition', 'microbatch', 'batch_policy', 'selection_policy',
                'input_scale_policy', 'input_scale', 'target_scale', 'schedule', 'time_cap',
                'score_policy', 'fresh_cache_sha256', 'fresh_runner_sha256')
        self.run.config.update({key: config[key] for key in keys if key in config}, allow_val_change=True)

    def log(self, values):
        self.run.log(values)

    def checkpoint(self, directory, force=False):
        if not (directory / 'resume-last.pt').exists():
            return
        now = time.monotonic()
        if not force and now - self.last_upload < 300:
            return
        artifact = self.wandb.Artifact(name=f"{self.run.id}-checkpoint", type='checkpoint',
                                       metadata=self.metadata)
        for filename in ('config.json', 'optimizer-steps.csv', 'learning-curves.csv', 'metrics.json', 'best.pt', 'resume-last.pt'):
            path = directory / filename
            if path.exists():
                artifact.add_file(str(path), name=filename)
        self.run.log_artifact(artifact, aliases=['latest'])
        self.last_upload = now

    def finish(self, status, directory):
        self.run.summary['terminal_status'] = status
        self.checkpoint(directory, force=True)
        self.run.finish(exit_code=0 if status == 'complete' else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--out', type=Path, required=True, help='Dedicated durable campaign directory')
    p.add_argument('--campaign', required=True)
    p.add_argument('--code-commit', required=True)
    p.add_argument('--budget-seconds', type=float, required=True, help='Wall time for this session, at most 8 hours')
    p.add_argument('--wandb', action='store_true')
    p.add_argument('--worker-deadline', type=float, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 180 < args.budget_seconds <= 28800:
        p.error('budget must exceed 180 and be at most 28800 seconds')
    if args.worker_deadline is None:
        # Leave 120 seconds for notebook teardown, plus 60 for graceful finalization.
        start = PROCESS_STARTED
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                   '--worker-deadline', str(start + args.budget_seconds - 180)]
        child = subprocess.Popen(command, start_new_session=True)
        try:
            code = child.wait(timeout=max(0, start + args.budget_seconds - 120 - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            print('CAMPAIGN_WATCHDOG_STOPPED_PARTIAL', flush=True)
            return
        if code:
            raise SystemExit(code)
        return
    deadline = args.worker_deadline
    args.out.mkdir(parents=True, exist_ok=True)
    identity = {'campaign': args.campaign, 'code_commit': args.code_commit,
                'manifest_sha256': args.manifest_sha256, 'recipes': list(screen.RECIPES)}
    identity_path = args.out / 'campaign.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('Campaign identity differs from existing output')
    else:
        screen.write_json(identity_path, identity)
    folds, audit, manifest = fresh.load_cached_inputs(args.cache, args.manifest_sha256)
    screen.load_calendar_prices = lambda *a, **kw: (None, None, manifest['cleaning'])
    screen.build_screen_folds = lambda *a, **kw: (folds, audit)
    screen.fit_scales = lambda fit: (manifest['scales']['input'], __import__('numpy').asarray(manifest['scales']['targets']))
    for recipe in screen.RECIPES:
        directory = args.out / recipe
        if (directory / 'metrics.json').exists():
            continue
        if time.monotonic() >= deadline:
            print('CAMPAIGN_BUDGET_EXHAUSTED', flush=True)
            return
        resume = directory.exists()
        if resume and not (directory / 'resume-last.pt').exists():
            raise RuntimeError(f'Incomplete setup without checkpoint: {directory}; inspect before retry')
        screen.SETTINGS.update({k: v for k, v in screen.RECIPES[recipe].items() if k != 'objective'})
        screen.SETTINGS['min_lr'] = screen.SETTINGS['lr'] / 10
        metadata = {'campaign': args.campaign, 'recipe': recipe, 'code_commit': args.code_commit,
                    'cache_manifest_sha256': args.manifest_sha256}
        observer = WandbObserver(args.campaign, recipe, metadata) if args.wandb else None
        status = 'failed'
        try:
            status = screen.run(SimpleNamespace(out=directory, resume=resume, audit_only=False,
                prices=None, clock='decision', recipe=recipe, code_commit=args.code_commit,
                run_id=fresh.RUN_ID, deadline=deadline, observer=observer))
        finally:
            if observer:
                observer.finish(status, directory)
        if status != 'complete':
            print('CAMPAIGN_BUDGET_EXHAUSTED', flush=True)
            return
    print('CAMPAIGN_RECIPES_COMPLETE_NO_SCORE', flush=True)


if __name__ == '__main__':
    main()
