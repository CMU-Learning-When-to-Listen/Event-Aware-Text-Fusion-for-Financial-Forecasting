import numpy as np
from scripts.run_calendar_multiscale_reference import support, long_features

def sample():
    # Unequal early-close sessions and overnight gaps; six target bars stay intraday.
    days=np.arange(np.datetime64('2020-01-01'),np.datetime64('2020-01-24'))
    grid=np.concatenate([d.astype('datetime64[m]')+np.arange(10+(i%2))*np.timedelta64(5,'m') for i,d in enumerate(days)]).astype('datetime64[ns]')
    values=np.column_stack([np.arange(len(grid))+1000]*4).astype(float)
    return grid,values

def test_support_purges_boundaries_and_rejects_missing_bars():
    grid,_=sample(); ordinal=np.arange(len(grid)); a,starts,_=support(grid,ordinal,grid,grid[0],grid[-1]+np.timedelta64(5,'m'))
    assert len(a)>0 and np.all(starts<=a)
    a2,starts2,_=support(grid,ordinal,grid,grid[205],grid[-1]+np.timedelta64(5,'m'))
    assert np.all(grid[starts2]>=grid[205]) and len(a2)==0
    missing=150; keep=ordinal!=missing
    a3,_,report=support(grid[keep],ordinal[keep],grid,grid[0],grid[-1]+np.timedelta64(5,'m'))
    assert len(a3)<len(a) and report['rejected_missing_support']>0

def test_long_features_use_session_boundaries_and_no_future():
    grid,values=sample(); ordinal=np.arange(len(grid)); anchors=np.array([210,211]); x=long_features(values,ordinal,grid,anchors)
    changed=values.copy();changed[212:]*=3
    np.testing.assert_allclose(x,long_features(changed,ordinal,grid,anchors))
    session_start=np.flatnonzero(grid.astype('datetime64[D]')==grid[210].astype('datetime64[D]'))[0]
    assert np.isclose(x[0,0],10000*np.log(values[210,3]/values[session_start,0]))
    assert x.shape==(2,9)
