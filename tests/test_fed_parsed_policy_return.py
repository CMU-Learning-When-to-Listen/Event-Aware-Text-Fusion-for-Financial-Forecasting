import sys
import types
import numpy as np
import pytest
from scripts import run_fed_parsed_policy_return as m


def test_purge_full_support_and_same_masks():
    supports = [{1,2},{3,4},{2,5},{8}]
    assert m.purge(np.array([0,1]),np.array([2,3]),supports).tolist()==[1]
    f={'queries':np.zeros((3,6,128)), 'metadata':np.zeros((3,15)),
       'masks':np.array([[1,0],[1,1],[0,0]]), 'values':np.zeros((3,7))}
    base=m.designs(f,'metadata'); augmented=m.designs(f,'parsed')
    for x,z in zip(base,augmented):
        np.testing.assert_array_equal(x,z[:,:x.shape[1]])
        np.testing.assert_array_equal(x[:,-2:],f['masks'])


def test_residual_target_and_certification(monkeypatch):
    seen=[]
    def fake_solve(x,y,w,alpha):
        seen.append(y.copy())
        return np.zeros(x.shape[1]),0.,{'certified':True}
    monkeypatch.setitem(sys.modules,'scripts.run_fed_convex_mae_reference',types.SimpleNamespace(solve_mae=fake_solve))
    f={'queries':np.zeros((3,6,128)), 'metadata':np.zeros((3,15)), 'masks':np.zeros((3,2)),
       'values':np.zeros((3,7)), 'base':np.ones((3,6)), 'market_et':np.array(['a','b','c'])}
    y=np.full((3,2),5.)
    pred,cert,_=m.fit_predict_pair(f,y,np.array([0,1]),np.array([2]),'parsed',100.,2.)
    np.testing.assert_allclose(seen,[[2.,2.],[2.,2.]])
    np.testing.assert_allclose(pred,[[1.,1.]])
    assert all(c['certified'] for c in cert)
    seen.clear()
    m.fit_predict_pair(f,np.ones((3,2)),np.array([0,1]),np.array([2]),'parsed',100.,2.)
    np.testing.assert_allclose(seen,[[0.,0.],[0.,0.]])


def test_current_and_donor_are_strictly_prior(monkeypatch):
    class Fake:
        @staticmethod
        def extract(r): return r['label']
    monkeypatch.setattr(m,'extractor',lambda:(Fake,'hash'))
    base=[{'market_et':'2017-01-01T10:00:00-05:00','text_cutoff_utc':'2017-01-01T15:05:00Z',
           'event_id':f'{i:03}','label':{'lower':i,'upper':i+.25,'action':'maintain'}} for i in range(71)]
    base[-1]['market_et']='2017-01-02T10:00:00-05:00'; base[-1]['text_cutoff_utc']='2017-01-02T15:05:00Z'
    masks,values=m.content_features(base)
    assert masks[0].tolist()==[1,0] and masks[-1].tolist()==[1,1]
    assert values[-1,-2:].tolist()==[1,1]


def test_selection_never_opens_late_targets_and_keeps_zero(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    ids=np.array([f'e{i:03}' for i in range(171)])
    dates=np.array(['2015-01-01']*50+['2017-01-01']*64+['2018-01-01']*57)
    f={'event_ids':ids,'market_et':np.array([f'{d}T{i%24:02}:00:00Z' for i,d in enumerate(dates)]),
       'base':np.zeros((171,6))}
    fit=np.arange(50); sel=np.arange(50,114); early=np.arange(114); late=np.arange(114,171)
    early_path=tmp_path/'early-targets.npz'
    np.savez_compressed(early_path,event_ids=ids[early],returns=np.zeros((114,2)))
    manifest_path=tmp_path/'input-manifest.json'; manifest_path.write_text('{}')
    manifest={'files':{'early-targets.npz':m.sha(early_path)}}
    monkeypatch.setattr(m,'validate_features',lambda a:(manifest,f,dates,fit,sel,early,late))
    audit_path=tmp_path/'audit.json'
    audit_path.write_text(json.dumps({'backbone_clock':'decision','selection_only':True,
        'input_policy':'model-default-v2','split_documents':{'train':171},
        'checkpoint_sha256':'3423133b4394d31529152db7730a34d7ad0af20e723f0e450eed336d2c80aa9a',
        'correction_scale_bp':1.}))
    def fake_fit(f,y,fit,other,arm,alpha,scale):
        assert not np.isfinite(y[late]).any()
        return np.zeros((len(other),2)),[{'certified':True}],{}
    monkeypatch.setattr(m,'fit_predict_pair',fake_fit)
    args=SimpleNamespace(out=tmp_path/'out',manifest=manifest_path,reader_audit=audit_path,
                         reader_audit_sha256=m.sha(audit_path))
    m.select(args)
    result=json.loads((args.out/'selection.json').read_text())
    assert result['selected_alpha']=={'metadata':0.,'parsed':0.}
    assert not result['late_labels_opened'] and not (tmp_path/'late-targets.npz').exists()
