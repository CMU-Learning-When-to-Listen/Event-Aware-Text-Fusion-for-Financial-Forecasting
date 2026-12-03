import numpy as np
import pytest
import torch
from scripts.probe_event_semantic_trainability import (choose_vectors,load_fit_fields,make_targets,normalized_mae,model_inputs)


def test_paired_target_and_metadata_floor():
    torch.manual_seed(4)
    base=torch.randn(16,6)*3;width=torch.rand(16,6,2)*12+.1
    target,delta=make_targets(base,width)
    assert torch.all(delta<=2) and torch.all(delta>0)
    torch.testing.assert_close(target[0::2]+target[1::2],2*base,rtol=1e-6,atol=1e-6)
    for prediction in (base,base+0.3,base+100):
        assert normalized_mae(prediction.repeat_interleave(2,dim=0),target,delta).item()>=1-1e-5
    assert normalized_mae(target,target,delta).item()==0


def test_vector_selection_uses_only_fit_and_unit_vectors():
    bank=np.zeros((5,1024),np.float32);bank[0,0]=1;bank[1,1]=1;bank[2,0]=-1;bank[3,0]=1;bank[4,0]=-1
    offsets=np.array([0,2,4,5]);idx,v,cos=choose_vectors(bank,offsets,[0,1])
    np.testing.assert_array_equal(idx,[0,2]);assert cos==pytest.approx(-1)
    np.testing.assert_allclose(np.linalg.norm(v,axis=1),1)
    bank[2]*=2
    with pytest.raises(ValueError,match='non-unit'):choose_vectors(bank,offsets,[0,1])


def test_no_target_fields_materialized():
    class Guarded:
        def __getitem__(self,k):
            if k in ('returns','targets_bp','dev_indices'):raise AssertionError('forbidden field')
            return k
    fields=load_fit_fields(Guarded())
    assert 'targets_bp' not in fields and 'dev_indices' not in fields


def test_scaling_changes_only_semantic_vectors_and_pairs_match():
    v=np.zeros((2,1024),np.float32);v[0,0]=1;v[1,0]=-1
    d={'history':np.arange(16*4*35,dtype=np.float32).reshape(16,4,35),'minutes':np.zeros((16,35)),
       'metadata':np.arange(16*15,dtype=np.float32).reshape(16,15),'current_age':np.arange(16,dtype=np.float32)}
    native=model_inputs(d,np.arange(16),v,2.,torch.device('cpu'),1.)
    scaled=model_inputs(d,np.arange(16),v,2.,torch.device('cpu'),32.)
    for i in (0,1,2,4,5,6,7,8):torch.testing.assert_close(native[i],scaled[i])
    torch.testing.assert_close(scaled[3],native[3]*32)
    for i in (0,1,2,4,7):torch.testing.assert_close(native[i][::2],native[i][1::2])
    assert torch.equal(native[3][0,0],-native[3][1,0])
