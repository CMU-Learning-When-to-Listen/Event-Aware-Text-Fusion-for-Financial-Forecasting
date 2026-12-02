import numpy as np
import pytest
from scripts.prepare_volatility_full_events import refit_metadata


def test_weighted_all_event_fit_and_reconstruction():
    rng=np.random.default_rng(4);raw=rng.normal(size=(7,15));old_mean=rng.normal(size=15);old_scale=np.arange(1,16,dtype=float)
    encoded=((raw-old_mean)/old_scale).astype(np.float32);weights=np.array([.5,.5,1,1,1,1,1])
    normalized,receipt=refit_metadata({'metadata':encoded,'weights':weights},{'weighted_fit_only':True,'mean':old_mean,'scale':old_scale})
    reconstructed=encoded.astype(np.float64)*old_scale+old_mean
    expected=np.average(reconstructed,axis=0,weights=weights)
    assert np.allclose(receipt['mean'],expected,atol=1e-12)
    assert np.allclose(np.average(normalized,axis=0,weights=weights),0,atol=1e-6)
    assert receipt['weighted_all_training'] and receipt['n_events']==7 and not receipt['inverse_reconstruction_bitwise_original']


def test_invalid_weights_or_scaler_rejected():
    d={'metadata':np.zeros((2,15),np.float32),'weights':np.array([1.,0.])}
    old={'weighted_fit_only':True,'mean':np.zeros(15),'scale':np.ones(15)}
    with pytest.raises(ValueError):refit_metadata(d,old)
    d['weights']=np.ones(2);old['scale'][0]=0
    with pytest.raises(ValueError):refit_metadata(d,old)
