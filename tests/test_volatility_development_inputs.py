import numpy as np
import pytest
from scripts.prepare_volatility_development_inputs import remap_donors,instant_weights,transform_metadata


def test_excluded_donor_chain_repaired_uses_actual_decision_age():
    inst=np.array(['2018-01-01T10:00:00+00:00','2018-01-02T10:00:00+00:00','2018-01-03T10:00:00+00:00','2018-01-04T10:00:00+00:00'])
    prev=np.array([-1,0,1,2]);keep=np.array([0,2,3]);current=np.log1p(np.array([.25,.5,1.,2.]))
    donor,past,changed=remap_donors(prev,keep,inst,current)
    assert donor.tolist()==[-1,0,1] and changed==1
    assert past[1]==pytest.approx(np.log1p(1+48),rel=1e-6)
    assert past[2]==pytest.approx(np.log1p(2+24),rel=1e-6)
    assert past[0]==0


def test_future_and_cyclic_donor_chains_rejected():
    dates=np.array(['2018-01-01T00:00:00Z','2018-01-02T00:00:00Z','2018-01-03T00:00:00Z'])
    with pytest.raises(ValueError):remap_donors(np.array([1,-1,0]),[0,2],dates,[0,0,0])
    with pytest.raises(ValueError):remap_donors(np.array([-1,2,1]),[2],dates,[0,0,0])


def test_release_weights_and_two_stage_scaler():
    assert np.allclose(instant_weights(['a','a','b','c','c','c']),[.5,.5,1,1/3,1/3,1/3])
    old={'mean':np.arange(15.),'scale':np.full(15,2.)};new={'mean':np.arange(15.)+1,'scale':np.full(15,4.)}
    x=np.arange(30,dtype=np.float32).reshape(2,15)
    assert np.allclose(transform_metadata(x,old,new),(2*x-1)/4)
    new['scale'][0]=0
    with pytest.raises(ValueError):transform_metadata(x,old,new)


@pytest.mark.parametrize('unit',['ns','us'])
def test_datetime_resolution_cannot_change_age(monkeypatch,unit):
    import pandas as pd
    import scripts.prepare_volatility_development_inputs as module
    original=pd.to_datetime
    def force_unit(*a,**kw):return original(*a,**kw).as_unit(unit)
    monkeypatch.setattr(module.pd,'to_datetime',force_unit)
    dates=np.array(['2017-01-01T00:00:00Z','2017-02-01T00:00:00Z'])
    donor,age,_=module.remap_donors(np.array([-1,0]),np.array([0,1]),dates,np.log1p([.5,1.]))
    assert donor.tolist()==[-1,0]
    assert age[1]==pytest.approx(np.log1p(1+31*24),rel=1e-6)
