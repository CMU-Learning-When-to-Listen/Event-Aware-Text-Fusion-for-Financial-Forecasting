import numpy as np
import pytest
from scripts.run_fed_price_text_references import price_features, physical_support, matrices


def test_price_summaries_use_only_observed_values_and_reject_future():
    close=np.arange(35,dtype=float)
    history=np.stack([close,close+2,close-1,close])[None]
    minutes=np.arange(-175,0,5,dtype=float)[None]
    x=price_features(history,minutes)
    np.testing.assert_array_equal(x[0,:5],[1,3,6,12,34])
    assert x.shape==(1,12) and x[0,7]==1
    minutes[0,-1]=1
    with pytest.raises(ValueError,match='available'):
        price_features(history,minutes)


def test_support_timestamps_are_exact_and_find_overlap():
    minutes=np.tile(np.arange(-175,0,5,dtype=np.float32),(2,1))
    support=physical_support(['2020-01-29T14:00','2020-01-29T14:05'],minutes)
    assert len(support[0])==42 and len(support[0]&support[1])==41
    # A large overnight offset must remain exact, not float32 nanosecond-rounded.
    minutes[0,0]=-1055
    support=physical_support(['2020-01-29T14:00','2020-01-29T14:05'],minutes)
    expected=np.datetime64('2020-01-29T01:30','ns').astype(np.int64)  #19:05UTC minus1055min.
    assert expected in support[0]


def test_evaluation_values_do_not_change_fitted_scaling_or_categories():
    rows=[{'market_et':'2020-01-29T14:00-05:00','event_type':'statement'},
          {'market_et':'2020-01-30T14:00-05:00','event_type':'minutes'}]
    features={'price':np.arange(24.).reshape(2,12),'availability':np.ones((2,3)),
              'full':np.tile(np.arange(1024.),(2,1))}
    _,_,a=matrices('PriceMetadataFull',rows,rows,features,features)
    changed={k:v+10000 for k,v in features.items()}
    _,_,b=matrices('PriceMetadataFull',rows,rows,features,changed)
    np.testing.assert_array_equal(a.mean_,b.mean_)
    np.testing.assert_array_equal(a.scale_,b.scale_)
