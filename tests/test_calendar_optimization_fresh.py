import json
from pathlib import Path
import pytest
import torch
from scripts import run_calendar_optimization as screen
from scripts import prepare_calendar_optimization_inputs as cache
from scripts import score_calendar_optimization_fresh as fresh
from scripts.score_calendar_optimization import freeze_choice, claim_score
from model.prediction_token_transformer import PredictionTokenTransformer


def make_records(root):
    m = {'contract': {'settings': dict(screen.SETTINGS)}, 'scales': {'input': 2., 'targets': [1.]*6, 'median': [0.]*6},
         'cleaning': {}, 'audit': {'folds': {'fit': {'retained_windows': 1}, 'select': {'retained_windows': 1}}, 'cross_fold_shared_bars': {'fit_select': 0}}}
    for recipe, spec in screen.RECIPES.items():
        p = root / recipe; p.mkdir()
        settings = dict(screen.SETTINGS, **{k:v for k,v in spec.items() if k != 'objective'}); settings['min_lr'] = settings['lr']/10
        cfg = {'run_id': fresh.RUN_ID, 'recipe': recipe, 'clock': 'decision', 'cohort_id':'SPX-PX6-CAL-GRID5-DEC-v1',
            'architecture':'none+Transformer128x4~none~none', 'code_commit':'a'*40, 'price_sha256':fresh.PRICE_SHA256, 'settings': settings,
            'source_sha256': {str(x):screen.sha(screen.ROOT / x) for x in ('scripts/run_calendar_optimization.py','data/decision_price_endpoints.py','data/dense_price_endpoints.py','model/prediction_token_transformer.py')},
            'fresh_cache_sha256':'pin', 'fresh_runner_sha256':cache.sha(screen.ROOT / 'scripts/run_calendar_optimization_fresh.py'),
            'input_scale':2., 'target_scale':[1.]*6, 'fit_median_bp':[0.]*6, 'cleaning':{}, **m['audit'],
            'objective':spec['objective'], 'microbatch':screen.MICROBATCH, 'precision':'FP32 parameters/optimizer; BF16 CUDA autocast',
            'objective_definition':'smooth: per-horizon RMS normalized SmoothL1; mae: raw bp MAE / mean fit target RMS',
            'batch_policy':'one AdamW step per logical batch; weighted microbatch gradients',
            'schedule':'examples seen: 2 fit epochs warmup, cosine through epoch60 to one-tenth initial LR',
            'time_cap':'1800 cumulative optimizer-step seconds; evaluation/IO excluded; checked between batches',
            'selection_policy':'all recipes SELECT only; separate root-selected winner can score after screen freezes',
            'input_scale_policy':'this clock fit-history RMS; the clock effect includes the normalization change',
            'score_policy':'no score constructed/evaluated during recipe fit; selected winner scored separately',
            'bar_clock':'bar-start ET inferred, not vendor confirmed; PE uses bar-end UTC offsets',
            'original_validation_labels_computed':False, 'market_test_scored':False}
        torch.save({'config':cfg, 'selected_epoch':1, 'input_scale':2., 'target_scale':[1.]*6,
                    'state_dict':PredictionTokenTransformer(depth=4,dropout=.1).state_dict()}, p/'best.pt')
        record={'run_id':fresh.RUN_ID,'recipe':recipe,'clock':'decision','configuration':cfg,'score_evaluations':0,
                'market_test_scored':False,'stop_reason':'max_epochs','selected_epoch':1,'epochs_completed':1,
                'updates':1,'examples_seen':1,'selected_select':{'mean_mae_bp':1.},'best_checkpoint_sha256':screen.sha(p/'best.pt')}
        (p/'metrics.json').write_text(json.dumps(record))
    return m


def test_complete_fresh_selection_and_reject_old_or_modified(tmp_path):
    m=make_records(tmp_path); records, hashes=fresh.validate_candidates(tmp_path,m,'pin')
    assert len(hashes)==7 and freeze_choice({r:v['selected_select']['mean_mae_bp'] for r,v in records.items()}) == sorted(screen.RECIPES)[0]
    p=tmp_path/fresh.REFERENCE/'metrics.json'; original=p.read_text(); v=json.loads(original)
    v['run_id']='calendar-clock-pair-v1'; p.write_text(json.dumps(v))
    with pytest.raises(ValueError,match='configuration'): fresh.validate_candidates(tmp_path,m,'pin')
    p.write_text(original)
    with pytest.raises(ValueError,match='configuration'): fresh.validate_candidates(tmp_path,m,'wrong pin')
    (tmp_path/fresh.REFERENCE/'best.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='checkpoint hash'): fresh.validate_candidates(tmp_path,m,'pin')


def test_missing_arm_and_exclusive_receipt(tmp_path):
    m=make_records(tmp_path); (tmp_path/fresh.REFERENCE/'metrics.json').unlink()
    with pytest.raises(FileNotFoundError): fresh.validate_candidates(tmp_path,m,'pin')
    choice=tmp_path/'frozen'; choice.write_text('{}'); receipt=tmp_path/'score-started.json'
    claim_score(receipt,choice,tmp_path/'out',fresh.REFERENCE)
    with pytest.raises(FileExistsError): claim_score(receipt,choice,tmp_path/'out2',fresh.REFERENCE)


def test_run_freezes_and_claims_before_prices_and_rejects_repeat(tmp_path, monkeypatch):
    from types import SimpleNamespace
    root = tmp_path / 'screen'; root.mkdir()
    records = {r: {'selected_select': {'mean_mae_bp': float(i)}, 'configuration': {'code_commit': 'a' * 40}}
               for i, r in enumerate(screen.RECIPES)}
    fake_hashes = {r: {'metrics_sha256': 'm', 'checkpoint_sha256': 'c'} for r in records}
    monkeypatch.setattr(fresh, 'load_cached_inputs', lambda *a: ({}, {}, {}))
    monkeypatch.setattr(fresh, 'validate_candidates', lambda *a: (records, fake_hashes))
    monkeypatch.setattr(fresh.torch.cuda, 'device_count', lambda: 1)
    calls = []
    def sentinel(*args, **kwargs):
        calls.append(True)
        frozen = tmp_path / 'out1' / 'frozen-choice.json'
        assert frozen.exists() and (root / 'score-started.json').exists()
        assert json.loads(frozen.read_text())['candidates'] == fake_hashes
        raise RuntimeError('sentinel: no prices read')
    monkeypatch.setattr(fresh, 'load_calendar_prices', sentinel)
    args = SimpleNamespace(cache=tmp_path/'cache', manifest_sha256='pin', screen_root=root,
                           prices=tmp_path/'prices', out=tmp_path/'out1', code_commit='a'*40)
    with pytest.raises(RuntimeError, match='sentinel'): fresh.run(args)
    args.out = tmp_path/'out2'
    with pytest.raises(FileExistsError): fresh.run(args)
    assert len(calls) == 1


def test_run_bad_candidate_never_reads_prices(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(fresh, 'load_cached_inputs', lambda *a: ({}, {}, {}))
    def reject(*args): raise ValueError('bad candidate')
    monkeypatch.setattr(fresh, 'validate_candidates', reject)
    monkeypatch.setattr(fresh, 'load_calendar_prices', lambda *a, **k: pytest.fail('price access'))
    args = SimpleNamespace(cache=tmp_path/'cache', manifest_sha256='pin', screen_root=tmp_path,
                           prices=tmp_path/'prices', out=tmp_path/'out', code_commit='a'*40)
    with pytest.raises(ValueError, match='bad candidate'): fresh.run(args)
    assert not (tmp_path/'score-started.json').exists()
