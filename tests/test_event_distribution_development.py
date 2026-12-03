import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts.prepare_event_distribution_development import verify_freeze, prepare, require_disjoint_support, calculate_origins, ARMS, DENSE_SHA
from scripts.encode_fed_qwen_chunks import sha
from scripts.audit_fed_text_semantics import previous_public


def frozen(tmp):
    arms = {}
    for name in ARMS:
        d = tmp / name; d.mkdir()
        cp = d / 'weights.pt'; cp.write_bytes(name.encode()); digest = sha(cp)
        status = d / 'status.json'; status.write_text(json.dumps({'status':'complete', 'checkpoint_sha256':digest}))
        arms[name] = {'checkpoint_path':f'{name}/weights.pt', 'status_path':f'{name}/status.json',
                      'checkpoint_sha256':digest, 'status_sha256':sha(status), 'foundation_sha256':'a'*64,
                      'initial_tensor_sha256':'b'*64, 'final_tensor_sha256':'c'*64,
                      'selected_passes':3, 'optimizer_updates':3, 'examples_seen':10, 'replay_seen':10}
    obj = {'schema':'event-distribution-refit-freeze-v1', 'status':'complete', 'arms':arms,
           'selection_sha256':'a'*64, 'event_pack_sha256':'b'*64, 'event_audit_sha256':'c'*64,
           'dense_manifest_sha256':DENSE_SHA, 'source_commit':'d'*40,
           'metadata_scaler':{'weighted_all_training':True,'mean':[0]*15,'scale':[1]*15}}
    path = tmp/'freeze.json'; path.write_text(json.dumps(obj)); return path, obj


def test_freeze_checks_all_arms_status_hash_and_containment(tmp_path):
    path, obj = frozen(tmp_path)
    assert verify_freeze(path, sha(path))['status'] == 'complete'
    (tmp_path/'joint-Text'/'weights.pt').write_bytes(b'tamper')
    with pytest.raises(ValueError): verify_freeze(path, sha(path))
    obj['arms']['joint-Text']['checkpoint_path'] = '../outside.pt'; path.write_text(json.dumps(obj))
    with pytest.raises(ValueError): verify_freeze(path, sha(path))


def test_freeze_gate_runs_before_any_input_access(tmp_path):
    missing = tmp_path/'missing'
    args = SimpleNamespace(freeze=missing, freeze_sha256='0'*64)
    with pytest.raises(FileNotFoundError): prepare(args)
    # No fields for train, development, or market paths exist on args: touching them would raise AttributeError.


def test_alignment_checks_cutoff_and_market():
    row = {'event_id':'x', 'event_type':'fomc_statement', 'market_et':'2018-01-02T14:00:00-05:00',
           'text_cutoff_utc':'2018-01-02T19:00:00+00:00'}
    alignment = pd.DataFrame([{'event_id':'x','available_et':'2018-01-02 14:05:00',
                               'market_et':'2018-01-02 14:00:00','event_type':'fomc_statement'}]).set_index('event_id')
    assert calculate_origins([row], alignment) == [pd.Timestamp('2018-01-02 14:05')]
    row['text_cutoff_utc'] = '2018-01-02T19:01:00+00:00'
    with pytest.raises(ValueError): calculate_origins([row], alignment)


def test_full_support_intersection_fails_including_future_target():
    train = np.array(['2018-01-02T10:00'], dtype='datetime64[m]')
    minutes = np.array([[-10, -5, 0]], dtype=np.float32)
    with pytest.raises(ValueError): require_disjoint_support(train, minutes, np.array(['2018-01-02T10:30'], dtype='datetime64[m]'), minutes)
    require_disjoint_support(train, minutes, np.array(['2018-01-03T10:00'], dtype='datetime64[m]'), minutes)


def test_donors_use_combined_strictly_prior_pool():
    def row(name, timestamp):
        t = pd.Timestamp(timestamp, tz='America/New_York')
        return {'event_id':name, 'event_type':'fomc_statement', 'market_et':t.isoformat(), 'text_cutoff_utc':t.tz_convert('UTC').isoformat()}
    rows = [row('train', '2017-01-03 14:00'), row('val-first', '2018-01-03 14:00'),
            row('val-same', '2018-01-03 14:00'), row('val-later', '2018-02-03 14:00')]
    donors = previous_public(rows)
    assert donors.tolist()[:3] == [-1, 0, 0]
    assert donors[3] in (1, 2) and donors[3] != 3
