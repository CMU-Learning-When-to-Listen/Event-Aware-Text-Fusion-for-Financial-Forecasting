import numpy as np
import pytest
from scripts.run_fed_forward_text_reference import ARM, design, prior_release


def test_prior_release_excludes_same_time_future_and_other_kind():
    row={'event_type':'fomc_minutes','market_et':'2026-07-08T14:00:00-04:00'}
    metadata=[{'event_type':kind,'market_et':time,'event_id':event} for kind,time,event in [
        ('fomc_minutes','2026-05-20T14:00:00-04:00','earlier'),
        ('fomc_minutes','2026-07-08T14:00:00-04:00','same'),
        ('fomc_minutes','2026-08-19T14:00:00-04:00','future'),
        ('fomc_statement','2026-06-17T14:00:00-04:00','other')]]
    assert prior_release(row,metadata)==('earlier',49.)
    with pytest.raises(ValueError): prior_release(row,metadata[1:])


def test_design_matches_frozen_column_order_and_scaling():
    head={ARM+'_categories_0':np.array(['fomc_minutes','fomc_statement','x','y','z']),
          ARM+'_categories_1':np.array(['0','1','2','3','4']),
          ARM+'_scaler_mean':np.arange(1039,dtype=float),
          ARM+'_scaler_scale':np.full(1039,2.)}
    row={'event_type':'fomc_minutes','market_et':'2026-07-08T14:00:00-04:00','previous_gap_days':49}
    full=np.zeros((1,1024));full[0,0]=1
    x=design([row],[99],full,head)[0]
    assert np.allclose(x[:10],(np.array([1,0,0,0,0,0,0,1,0,0])-np.arange(10))/2)
    assert np.allclose(x[10:15],(np.array([-.5,-np.sqrt(3)/2,np.log(100),1,np.log(50)])-np.arange(10,15))/2)
    assert x[15]==(1-15)/2
