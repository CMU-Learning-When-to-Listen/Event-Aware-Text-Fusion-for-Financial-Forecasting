import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_fed_joint_reader_pilot as pilot
from scripts import build_fed_dec_train_cache as builder


def test_selected_model_and_scales_only(tmp_path, monkeypatch):
    checkpoint, manifest, status = [tmp_path / n for n in ('checkpoint', 'manifest', 'status')]
    manifest.write_text(json.dumps({'contract': {'clock': 'decision', 'fit_end': '2016-01-01',
        'select_end': '2018-01-01', 'cohort_id': 'SPX-PX6-CAL-GRID5-DEC-v1'},
        'scales': {'input': 2., 'targets': [1, 2, 3, 4, 5, 6]}}))
    status.write_text(json.dumps({'status': 'complete', 'mode': 'cosine', 'epoch': 60,
        'best_epoch': 25, 'checkpoint_sha256': pilot.DEC_CHECKPOINT_SHA}))
    monkeypatch.setattr(pilot, 'sha', lambda path: pilot.DEC_MANIFEST_SHA if path == manifest else pilot.DEC_CHECKPOINT_SHA)
    curves = [{'epoch': i, 'complete_epoch': True, 'select_mean_mae_bp': abs(i-25)} for i in range(1, 61)]
    state = {'identity': {'protocol': 'calendar-full-schedule-v1', 'cache_manifest_sha256': pilot.DEC_MANIFEST_SHA,
        'code_commit': pilot.DEC_COMMIT, 'cohort': 'SPX-PX6-CAL-GRID5-DEC-v1'}, 'mode': 'cosine',
        'epoch': 60, 'cursor': 0, 'best_epoch': 25, 'curves': curves, 'best_model': {'selected': 25}, 'model': {'last': 60}}
    monkeypatch.setattr(pilot.torch, 'load', lambda *a, **k: state)
    class FakeModel:
        def __init__(self, **kwargs): pass
        def load_state_dict(self, weights, strict):
            assert weights == {'selected': 25} and strict
    monkeypatch.setattr(pilot, 'PredictionTokenTransformer', FakeModel)
    monkeypatch.setattr(pilot.subprocess, 'check_output', lambda *a, **k: 'a'*40)
    args = SimpleNamespace(selection_only=True, checkpoint=checkpoint, dec_manifest=manifest, checkpoint_metrics=status, code_commit='a'*40)
    result, _ = pilot.load_dec_checkpoint(args)
    assert result['state_dict'] == {'selected': 25} and result['target_scale'] == [1, 2, 3, 4, 5, 6]
    args.selection_only = False
    with pytest.raises(ValueError, match='train-only'):
        pilot.load_dec_checkpoint(args)
    args.selection_only = True
    state['best_epoch'] = 60
    with pytest.raises(ValueError, match='identity'):
        pilot.load_dec_checkpoint(args)


def test_builder_rejects_wrong_reference_before_any_data_load(tmp_path, monkeypatch):
    monkeypatch.setattr(builder.subprocess, 'check_output', lambda *a, **k: 'a'*40)
    args = SimpleNamespace(alignment=tmp_path/'alignment', reference=tmp_path/'ref', code_commit='a'*40)
    monkeypatch.setattr(builder, 'sha', lambda path: builder.INPUT_SHA256['alignment'] if path == args.alignment else 'wrong')
    monkeypatch.setattr(builder, 'load_rows', lambda *a: pytest.fail('training text must not be opened'))
    with pytest.raises(ValueError, match='EMB train cache'):
        builder.build(args)


def test_selected_artifact_recomputes_development_metric(tmp_path, monkeypatch):
    import torch
    monkeypatch.setitem(pilot.SETTINGS, 'max_updates', 0)
    q = torch.zeros((2, 6, 128))
    base = torch.tensor([[0., 0., 0., 2., 0., 4.], [0., 0., 0., 3., 0., 5.]])
    truth = torch.zeros((2, 2))
    weights = torch.tensor([1., 2.])
    data = (q, base, {}, truth, weights)
    out = tmp_path/'arm-inner.json'
    _, trace = pilot.fit_head(pilot.PriceResidual(), 'PriceOnly', data, data, 1., out,
                             save_selection=True, dev_ids=['event-a', 'event-b'])
    with np.load(tmp_path/'arm-inner-private-dev.npz', allow_pickle=False) as saved:
        loss = np.average(np.abs(saved['predictions'] - saved['truth']).mean(axis=1), weights=saved['weights'])
        assert saved['event_ids'].tolist() == ['event-a', 'event-b']
        assert loss == pytest.approx(trace['curve'][0]['dev_mae_bp'])
    checkpoint = torch.load(tmp_path/'arm-inner-private-selected.pt', weights_only=False)
    assert checkpoint['selected_updates'] == 0
