import hashlib
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts import conditional_spx_forward as m


def csv_fixture(path,bad_future=True):
    lines=[b'time,open,high,low,close\n']
    for stamp in m.HISTORY:lines.append((stamp+',100,101,99,100\n').encode())
    for stamp in m.FUTURE:lines.append((stamp+(',poison,non-numeric,future,DO_NOT_PARSE\n' if bad_future else ',101,101,101,101\n')).encode())
    path.write_bytes(b''.join(lines));return path

def test_future_prices_remain_opaque_before_prediction(tmp_path):
    rows=m.timestamp_rows(csv_fixture(tmp_path/'bars.csv'));h,t,anchor=m.history_from_rows(rows)
    assert h.shape==(4,35) and t.tolist()==list(np.arange(-170,1,5)) and anchor==100
    with pytest.raises(ValueError):m.target_from_rows(rows,anchor)

def test_bar_clock_and_outcome_alignment(tmp_path):
    rows=m.timestamp_rows(csv_fixture(tmp_path/'bars.csv',False));h,t,anchor=m.history_from_rows(rows)
    assert m.HISTORY[0]=='11:10' and m.HISTORY[-1]=='14:00' and m.FUTURE[0]=='14:05' and m.FUTURE[-1]=='14:30'
    assert np.allclose(m.target_from_rows(rows,anchor),10000*np.log(1.01))

def test_mutated_file_fails_both_hashes(tmp_path):
    p=csv_fixture(tmp_path/'bars.csv');data=p.read_bytes();a=hashlib.sha256(data).hexdigest();git=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest();m.verify_blob(p,a,git)
    p.write_bytes(data+b'changed')
    with pytest.raises(ValueError):m.verify_blob(p,a,git)

def test_prediction_receipt_failure_precedes_future_price_access(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'sources',lambda _: {})
    monkeypatch.setattr(m,'verify_cohort',lambda *a: {'events':[]})
    monkeypatch.setattr(m,'checked_text_reference',lambda *a: {})
    def no_outcome(*args):raise AssertionError('future price access before prediction receipt')
    monkeypatch.setattr(m,'timestamp_rows',no_outcome)
    feature=tmp_path/'f';feature.write_bytes(b'f');pred=tmp_path/'p';pred.write_bytes(b'p');receipt=tmp_path/'receipt';receipt.write_text('{}');audit=tmp_path/'audit';audit.write_text('{}')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    args=SimpleNamespace(code_commit='x',cohort=None,cohort_sha256='x',clock_receipt=None,clock_sha256='x',features=feature,features_sha256=sha(feature),audit=audit,audit_sha256=sha(audit),predictions=pred,predictions_sha256=sha(pred),receipt=receipt,receipt_sha256=sha(receipt),text_predictions=None,text_predictions_sha256='x',text_receipt=None,text_receipt_sha256='x',out=tmp_path/'out')
    with pytest.raises(ValueError,match='feature/source freeze mismatch'):m.score(args)
    assert not (tmp_path/'conditional-spx-score-started.json').exists()

def test_zero_head_proof_rejects_any_live_correction():
    meta={k:torch.zeros(2) for k in ('location.weight','location.bias','width.weight','width.bias')};text={k:torch.zeros(2) for k in ('location.weight','width.weight')};m.verify_zero_heads(meta,text)
    text['location.weight'][0]=.1
    with pytest.raises(ValueError,match='text head'):m.verify_zero_heads(meta,text)

def test_eight_date_bootstrap_is_finite_with_loo_range():
    out=m.bootstrap5(np.arange(8,dtype=float));assert out['gain_bp']==3.5 and out['block_dates']==5 and out['resamples']==5000 and out['seed']==23 and len(out['ci95_bp'])==2 and len(out['leave_one_date_out_gain_bp'])==8
    assert out['first_four_dates_gain_bp']==1.5 and out['last_four_dates_gain_bp']==5.5
    assert out['gain_bp_by_event_type']=={'minutes':3.,'statements':4.}
    assert out['leave_one_date_out_gain_range_bp']==pytest.approx([3.,4.])


def test_history_and_target_ohlc_ordering(tmp_path):
    path=csv_fixture(tmp_path/'bad.csv',False);raw=path.read_bytes().replace(b'11:10,100,101,99,100',b'11:10,100,98,99,100');path.write_bytes(raw)
    with pytest.raises(ValueError,match='ordering'):m.history_from_rows(m.timestamp_rows(path))
    path=csv_fixture(tmp_path/'bad-target.csv',False);raw=path.read_bytes().replace(b'14:30,101,101,101,101',b'14:30,101,99,100,101');path.write_bytes(raw)
    rows=m.timestamp_rows(path);m.history_from_rows(rows)
    with pytest.raises(ValueError,match='ordering'):m.target_from_rows(rows,100.)


def test_valid_feature_bad_prediction_receipt_still_blocks_outcome(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(m,'sources',lambda _: {})
    monkeypatch.setattr(m,'verify_cohort',lambda *a: {'events':[]})
    monkeypatch.setattr(m,'checked_text_reference',lambda *a: {})
    monkeypatch.setattr(m,'timestamp_rows',lambda *a: (_ for _ in ()).throw(AssertionError('outcome access before receipt')))
    feature=tmp_path/'features';feature.write_bytes(b'f');pred=tmp_path/'pred';pred.write_bytes(b'p');receipt=tmp_path/'receipt';receipt.write_text('{}')
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    audit=tmp_path/'audit';audit.write_text(json.dumps({'schema':'spx-forward-features-v1','status':'complete','features_sha256':digest(feature),'cohort_sha256':'cohort','clock_receipt_sha256':'clock','code_commit':'commit','source_sha256':{},'target_prices_parsed':False,'text_reference_predictions_sha256':'text-pred','text_reference_receipt_sha256':'text-receipt'}))
    a=SimpleNamespace(code_commit='commit',cohort=None,cohort_sha256='cohort',clock_receipt=None,clock_sha256='clock',features=feature,features_sha256=digest(feature),audit=audit,audit_sha256=digest(audit),predictions=pred,predictions_sha256=digest(pred),receipt=receipt,receipt_sha256=digest(receipt),text_predictions=None,text_predictions_sha256='text-pred',text_receipt=None,text_receipt_sha256='text-receipt',out=tmp_path/'score')
    with pytest.raises(ValueError,match='prediction freeze invalid'):m.score(a)
    assert not (tmp_path/'conditional-spx-score-started.json').exists()
