import numpy as np
import pytest
from scripts.audit_event_paragraph_interventions import identify_policy,choose_control,make_batches,intervene_current


def test_control_token_matching_and_tie():
    p=['policy','other','third','policy']
    assert choose_control(p,[100,91,109,100],0)==(1,True)
    assert choose_control(p,[100,80,120,100],0)==(1,False)
    assert identify_policy(['The Committee decided to lower the federal funds rate to 1/2 percent.','Other.'],'fomc_statement')==0
    assert identify_policy(['The Committee decided to lower the federal funds rate to 1/2 percent.'],'minutes') is None


def test_only_current_slots_change_and_past_stays_identical():
    bank=np.arange(24,dtype=np.float32).reshape(6,4)
    data={'chunk_embeddings':bank.copy(),'doc_offsets':np.array([0,2,4,6]),'donor_indices':np.array([-1,0,1]),'current_age':np.array([1.,2.,3.]),'past_age':np.array([0.,4.,5.])}
    ix=np.array([1,2]); policy=np.array([0,1]); control=np.array([1,0])
    base,past=make_batches(data,ix,policy,control,'baseline')
    for mode in ('policy_zero','control_zero','swap'):
        current,actualpast=make_batches(data,ix,policy,control,mode)
        assert all(np.array_equal(a,b) for a,b in zip(past,actualpast))
        assert np.array_equal(base[1],current[1]) and np.array_equal(base[2],current[2])
        assert np.array_equal(data['chunk_embeddings'],bank)
        for r in range(2):
            if mode=='policy_zero':
                assert np.all(current[0][r,policy[r]]==0)
                assert np.array_equal(current[0][r,control[r]],base[0][r,control[r]])
            elif mode=='control_zero':
                assert np.all(current[0][r,control[r]]==0)
                assert np.array_equal(current[0][r,policy[r]],base[0][r,policy[r]])
            else:
                assert np.array_equal(current[0][r,policy[r]],base[0][r,control[r]])
                assert np.array_equal(current[0][r,control[r]],base[0][r,policy[r]])


def test_padding_cannot_be_intervened():
    with pytest.raises(ValueError):intervene_current(np.ones((1,2,3)),np.array([[False,True]]),[0],[1],'swap')


def test_metadata_and_initial_head_invariance():
    import torch
    from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
    torch.set_num_threads(1);torch.manual_seed(3)
    scales=np.ones(6,dtype=np.float32)*10
    model=JointEarlyFusion(scales,foundation=DistributionPriceTransformer(scales)).eval()
    x=torch.randn(2,4,35);minutes=torch.arange(35,dtype=torch.float32).repeat(2,1);metadata=torch.randn(2,15)
    current=torch.randn(2,2,1024);cmask=torch.zeros(2,2,dtype=torch.bool);age=torch.ones(2,2)
    past=torch.randn(2,1,1024);pmask=torch.zeros(2,1,dtype=torch.bool);page=torch.ones(2,1)
    with torch.no_grad():
        for meta in (False,True):
            if meta:
                model.residual_head.weight.fill_(0.1);model.width_modulation.weight.fill_(0.1)
            a=model(x,minutes,metadata,current,cmask,past,pmask,age,page,metadata_only=meta)
            z=current.clone();z[:,0]=0
            b=model(x,minutes,metadata,z,cmask,past,pmask,age,page,metadata_only=meta)
            assert torch.equal(a['median'],b['median']) and torch.equal(a['quantiles'],b['quantiles'])
