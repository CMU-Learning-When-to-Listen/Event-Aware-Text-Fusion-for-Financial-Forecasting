import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import run_fed_joint_reader_pilot as pilot


def test_load_inputs_never_opens_validation(tmp_path, monkeypatch):
    price, qwen, text = (tmp_path / x for x in ('price', 'qwen', 'text'))
    for path in (price, qwen, text):
        path.mkdir()
    (price / 'metrics.json').write_text(json.dumps({'cohort_id': 'x', 'private_file_sha256': {'train.npz': 'hash'}}))
    (qwen / 'aggregate.json').write_text(json.dumps({'input_policy': 'model-default-v2', 'private_file_sha256': {'train.npz': 'hash'}}))
    cm = tmp_path / 'checkpoint.json'
    cm.write_text(json.dumps({'best_checkpoint_sha256': 'hash'}))
    config = {'source_sha256': {'model/prediction_token_transformer.py': 'hash'}, 'clock': 'embargo',
              'folds': {'select': {'upper_bar_end_inclusive': '2018-01-01'}, 'fit': {}}, 'code_commit': 'commit'}
    monkeypatch.setattr(pilot, 'sha', lambda path: 'hash' if 'val' not in str(path) else (_ for _ in ()).throw(AssertionError('validation access')))
    monkeypatch.setattr(pilot.torch, 'load', lambda *a, **k: {'config': config, 'selected_epoch': 1, 'target_scale': [1]})
    price_data = {'event_ids': np.array(['a']), 'anchor_times': np.array(['2018-01-01 00:00']),
                  'past_minutes': np.array([[0]]), 'text_cutoff_utc': np.array(['2018-01-01T04:00:00Z']),
                  'returns': np.zeros((1, 6))}
    text_data = {'event_ids': np.array(['a']), 'doc_offsets': np.array([0, 1]),
                 'chunk_embeddings': np.ones((1, 1024)), 'doc_token_counts': np.array([1])}
    def load(path, **kwargs):
        assert path.name == 'train.npz'
        return price_data if path.parent == price else text_data
    monkeypatch.setattr(pilot.np, 'load', load)
    monkeypatch.setattr(pilot, 'load_rows', lambda folder, split: [{'event_id': 'a'}] if split == 'train' else (_ for _ in ()).throw(AssertionError('validation text')))
    monkeypatch.setattr(pilot, 'full_embeddings', lambda t: np.ones((1, 1024)))
    monkeypatch.setattr(pilot, 'physical_support', lambda *a: [{1}])
    monkeypatch.setattr(pilot, 'chronological_split', lambda *a: (np.array([0]), np.array([0]), {}))
    monkeypatch.setattr(pilot, 'metadata', lambda *a: np.zeros((1, 15)))
    args = SimpleNamespace(price_cache=price, qwen_cache=qwen, text_dir=text, checkpoint=tmp_path/'checkpoint',
        checkpoint_metrics=cm, code_commit='commit', selection_only=True, run_id='new-run')
    data, _, audit = pilot.load_inputs(args)
    assert set(data['prices']) == {'train'}
    assert audit['run_id'] == 'new-run' and audit['input_policy'] == 'model-default-v2'
    assert audit['cross_split_shared_bar_endpoints'] is None


def test_selection_stops_before_final_fit(tmp_path, monkeypatch):
    audit = {'chronology': {}, 'split_documents': {'train': 2}, 'correction_scale_bp': 1.}
    data = {'n': 2, 'fit': np.array([0]), 'dev': np.array([1]), 'metadata': np.zeros((2, 15)),
            'rows': [{'market_et': 'a'}, {'market_et': 'b'}], 'train_truth': np.zeros((2, 2))}
    args = SimpleNamespace(out=tmp_path, audit_only=True, reviewed_audit_sha256=None, selection_only=True)
    monkeypatch.setattr(pilot, 'load_inputs', lambda args: (data, {}, audit))
    pilot.run(args)
    args.audit_only = False
    args.reviewed_audit_sha256 = 'incorrect'
    with pytest.raises(ValueError, match='exact reviewed audit'):
        pilot.run(args)
    args.reviewed_audit_sha256 = pilot.sha(tmp_path / 'audit.json')
    monkeypatch.setattr(pilot, 'cache_queries', lambda data, state, split: (torch.zeros((2, 6, 128)), torch.zeros((2, 6))))
    monkeypatch.setattr(pilot, 'instant_weights', lambda instants: np.ones(len(instants)))
    monkeypatch.setattr(pilot, 'design', lambda *a, **k: {})
    calls = []
    def fake_fit(template, name, train, dev, scale, out, updates=None):
        assert dev is not None and updates is None, 'final fit attempted'
        calls.append(name)
        return None, {'selected_updates': 0, 'completed_updates': 0, 'curve': [{'train_mae_bp': 1, 'dev_mae_bp': 1}]}
    monkeypatch.setattr(pilot, 'fit_head', fake_fit)
    pilot.run(args)
    assert calls == list(pilot.ARMS)
    assert (tmp_path / 'selection.json').is_file()
    assert not (tmp_path / 'validation-started.json').exists()
    assert not list(tmp_path.glob('*-final.json'))
