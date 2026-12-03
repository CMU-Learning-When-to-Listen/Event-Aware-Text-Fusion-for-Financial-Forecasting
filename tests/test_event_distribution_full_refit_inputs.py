from types import SimpleNamespace
import numpy as np
import pytest
import scripts.prepare_event_distribution_full_refit as prep
from data.decision_price_endpoints import calendar_anchor_indices
from scripts.run_calendar_optimization import fit_scales


def test_fold_union_and_cross_boundary_windows():
    start=np.datetime64('2020-01-01T00:00','ns'); upper=np.datetime64('2020-01-04T00:00','ns')
    times=np.arange(start,upper,np.timedelta64(5,'m')).astype('datetime64[ns]')
    ordinal=np.arange(len(times)); boundaries=(np.datetime64('2020-01-02'),np.datetime64('2020-01-03'))
    full=calendar_anchor_indices(times,ordinal,times[0],upper)
    folds, extra, audit=prep.audit_folds(times,ordinal,full,boundaries,upper)
    assert audit['union_is_disjoint_subset'] and len(extra)>0
    assert audit['safe_union_windows']+audit['full_only_windows']==len(full)
    assert sum(audit['full_only_by_boundary'].values())==len(extra)
    assert np.array_equal(np.sort(np.r_[*folds,extra]),full)
    with pytest.raises(ValueError): prep.audit_folds(times,ordinal,full[1:],boundaries,upper)


def test_full_scales_are_refit_on_all_examples():
    history=np.array([[[1.,2.]],[[10.,20.]]],dtype=np.float32)
    returns=np.array([[1.,2.],[10.,20.]],dtype=np.float64)
    inp, targets=fit_scales(SimpleNamespace(history=history,returns=returns))
    assert inp==pytest.approx(np.sqrt(np.mean(history.astype(float)**2)))
    np.testing.assert_allclose(targets,np.sqrt(np.mean(returns**2,axis=0)))
    assert inp != fit_scales(SimpleNamespace(history=history[:1],returns=returns[:1]))[0]


def test_event_raw_arrays_verified_and_scaler_refit(monkeypatch):
    n=171; ids=np.array([f'e{i:03}' for i in range(n)]);fit=np.arange(114);dev=np.arange(114,n)
    monkeypatch.setattr(prep,'FIT_IDS',prep.digest_ids(ids[fit]));monkeypatch.setattr(prep,'DEV_IDS',prep.digest_ids(ids[dev]))
    data={'event_ids':ids,'fit_indices':fit,'dev_indices':dev,'history':np.ones((n,4,35),dtype=np.float32),
          'minutes':np.zeros((n,35),dtype=np.float32),'targets_bp':np.ones((n,6)),
          'release_instants':np.array([f'i{i:03}' for i in range(n)]),'weights':np.ones(n),
          'metadata':np.tile(np.arange(n,dtype=np.float32)[:,None],(1,15))}
    price={'event_ids':ids,'history':data['history'].copy(),'past_minutes':data['minutes'].copy(),
           'returns':data['targets_bp'].copy(),'market_et':data['release_instants']}
    audit={'schema':'event-distribution-inputs-v1','prepared_npz_sha256':prep.EVENT_SHA,
           'chronology':{'fit_ids_sha256':prep.FIT_IDS,'dev_ids_sha256':prep.DEV_IDS,'cross_shared_bar_endpoints':0},
           'source_sha256':{'price_train':prep.PRICE_SHA,'dense_manifest':prep.NATIVE_SHA},
           'metadata_scaler':{'weighted_fit_only':True,'mean':[0.]*15,'scale':[1.]*15}}
    normalized, scaler=prep.verify_event_data(data,audit,price)
    assert scaler['weighted_all_training']; assert abs(normalized.mean())<1e-6
    assert scaler['mean'][0]==pytest.approx(85.)
    price['returns'][0,0]=2
    with pytest.raises(ValueError,match='raw DEC event price mismatch'): prep.verify_event_data(data,audit,price)


def test_saved_array_hash_and_schema(tmp_path):
    a=np.arange(12,dtype=np.float32).reshape(3,4)
    meta=prep.save_array(tmp_path,'history',a)
    assert meta['file']=='full-history.npy' and meta['shape']==[3,4] and meta['dtype']=='float32'
    assert meta['sha256']==prep.native.sha(tmp_path/meta['file'])
    np.testing.assert_array_equal(np.load(tmp_path/meta['file']),a)
    with pytest.raises(FileExistsError): prep.save_array(tmp_path,'history',a)
