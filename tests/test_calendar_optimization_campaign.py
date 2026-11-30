import json
import sys

from scripts import run_calendar_optimization_campaign as campaign


def test_run_ids_are_deterministic_and_distinct():
    assert campaign.run_id('campaign', 'recipe') == campaign.run_id('campaign', 'recipe')
    assert campaign.run_id('campaign', 'recipe') != campaign.run_id('campaign2', 'recipe')
    assert campaign.run_id('campaign', 'recipe') != campaign.run_id('campaign', 'other')


def test_campaign_skips_completed_and_stops_on_partial(tmp_path, monkeypatch):
    recipes = {'first': {'batch_size': 1, 'lr': 0.1, 'objective': 'smooth'},
               'second': {'batch_size': 1, 'lr': 0.1, 'objective': 'smooth'},
               'third': {'batch_size': 1, 'lr': 0.1, 'objective': 'smooth'}}
    monkeypatch.setattr(campaign.screen, 'RECIPES', recipes)
    monkeypatch.setattr(campaign.screen, 'SETTINGS', dict(campaign.screen.SETTINGS))
    for name in ('load_calendar_prices', 'build_screen_folds', 'fit_scales'):
        monkeypatch.setattr(campaign.screen, name, getattr(campaign.screen, name))
    monkeypatch.setattr(campaign.fresh, 'load_cached_inputs', lambda *_: ({}, {}, {'cleaning': {}, 'scales': {}}))
    monkeypatch.setattr(campaign.time, 'monotonic', lambda: 100.)
    completed = tmp_path / 'first'
    completed.mkdir()
    (completed / 'metrics.json').write_text('{}')
    partial = tmp_path / 'second'
    partial.mkdir()
    (partial / 'resume-last.pt').write_text('checkpoint')
    calls = []
    monkeypatch.setattr(campaign.screen, 'run', lambda args: calls.append(args) or 'campaign_budget')
    monkeypatch.setattr(sys, 'argv', ['campaign', '--cache', 'unused', '--manifest-sha256', 'pin',
        '--out', str(tmp_path), '--campaign', 'example', '--code-commit', 'abc',
        '--budget-seconds', '300', '--worker-deadline', '200'])
    campaign.main()
    assert len(calls) == 1 and calls[0].recipe == 'second' and calls[0].resume
    assert not (partial / 'metrics.json').exists()
    assert not (tmp_path / 'third').exists()
    assert json.loads((tmp_path / 'campaign.json').read_text())['recipes'] == list(recipes)


def test_expired_budget_does_not_start_recipe(tmp_path, monkeypatch):
    for name in ('load_calendar_prices', 'build_screen_folds', 'fit_scales'):
        monkeypatch.setattr(campaign.screen, name, getattr(campaign.screen, name))
    monkeypatch.setattr(campaign.fresh, 'load_cached_inputs', lambda *_: ({}, {}, {'cleaning': {}, 'scales': {}}))
    monkeypatch.setattr(campaign.time, 'monotonic', lambda: 200.)
    monkeypatch.setattr(campaign.screen, 'run', lambda *_: (_ for _ in ()).throw(AssertionError('started')))
    monkeypatch.setattr(sys, 'argv', ['campaign', '--cache', 'unused', '--manifest-sha256', 'pin',
        '--out', str(tmp_path), '--campaign', 'example', '--code-commit', 'abc',
        '--budget-seconds', '300', '--worker-deadline', '200'])
    campaign.main()
    assert not any((tmp_path / recipe).exists() for recipe in campaign.screen.RECIPES)


def test_wandb_rejects_nonprivate_project_before_init(monkeypatch):
    from types import SimpleNamespace
    import pytest
    fake_api = SimpleNamespace(default_entity='team', client=SimpleNamespace(execute=lambda *_: {'project': {'access': 'PUBLIC'}}))
    fake = SimpleNamespace(Api=lambda: fake_api, init=lambda **_: pytest.fail('must not initialize'))
    monkeypatch.setitem(sys.modules, 'wandb', fake)
    monkeypatch.setitem(sys.modules, 'wandb_gql', SimpleNamespace(gql=lambda query: query))
    with pytest.raises(RuntimeError, match='private'):
        campaign.WandbObserver('campaign', 'recipe', {})


def test_checkpoint_upload_only_explicit_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    added, logged = [], []
    class Artifact:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
        def add_file(self, path, name):
            added.append(name)
    observer = campaign.WandbObserver.__new__(campaign.WandbObserver)
    observer.wandb = SimpleNamespace(Artifact=Artifact)
    observer.run = SimpleNamespace(id='abc', log_artifact=lambda artifact, aliases: logged.append(aliases))
    observer.metadata = {'recipe': 'r'}
    observer.last_upload = 0.
    monkeypatch.setattr(campaign.time, 'monotonic', lambda: 500.)
    for name in ('resume-last.pt', 'config.json', 'optimizer-steps.csv', 'private-select-predictions.npz'):
        (tmp_path / name).write_text('x')
    observer.checkpoint(tmp_path)
    observer.checkpoint(tmp_path)
    assert set(added) == {'resume-last.pt', 'config.json', 'optimizer-steps.csv'}
    assert logged == [['latest']]
