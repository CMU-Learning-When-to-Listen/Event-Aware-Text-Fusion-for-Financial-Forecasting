import numpy as np
import pytest
import torch
from model.volatility_innovation import fit_volatility_calibration,step_volatility,VolatilityPriceTransformer
from scripts.run_volatility_price import loss_parts,params_digest,lr_at,digest_state


def samples():
    h=np.zeros((4,4,35),dtype=np.float32);t=np.tile(np.arange(35,dtype=np.float32)*5,(4,1));t[:,20:]+=1000
    for i in range(4):h[i,3]=np.arange(35)*(i+1);h[i,3,20:]+=1000
    y=np.tile(np.array([-4,-2,0,2,4,6],dtype=np.float32)[:,None],(1,6))
    # Two additional rows make empirical lower and upper tails nonzero.
    h=np.concatenate((h,h[:2]));t=np.concatenate((t,t[:2]))
    return h,t,y


def test_gap_exclusion_and_fit_only_calibration():
    h,t,y=samples();vol=step_volatility(torch.tensor(h),torch.tensor(t)).numpy()
    assert np.allclose(vol,[1,2,3,4,1,2])
    c=fit_volatility_calibration(h,t,y,10.,[3.]*6)
    assert c['vol_floor']>0 and c['vol_reference']==2
    assert np.asarray(c['width_scales']['local']).shape==(6,2)
    assert np.all(np.asarray(c['width_scales']['local'])>0)
    t[:]=0
    with pytest.raises(ValueError):fit_volatility_calibration(h,t,y,10.,[3.]*6)


def test_same_initial_parameters_detached_width_and_checkpoint_roundtrip(tmp_path):
    torch.set_num_threads(1);h,t,y=samples();c=fit_volatility_calibration(h,t,y,10.,[3.]*6)
    torch.manual_seed(7);g=VolatilityPriceTransformer(c,'global').eval()
    torch.manual_seed(7);local=VolatilityPriceTransformer(c,'local').eval()
    assert params_digest(g)==params_digest(local)
    out=local(torch.tensor(h),torch.tensor(t))
    assert torch.count_nonzero(out['median'])==0
    assert torch.all(out['quantiles'][:,:,0]<=out['quantiles'][:,:,1])
    assert torch.all(out['quantiles'][:,:,1]<=out['quantiles'][:,:,2])
    out['quantiles'][:,:,2].sum().backward()
    assert local.width_head.weight.grad is not None
    assert local.backbone.input_embedding.weight.grad is None or torch.count_nonzero(local.backbone.input_embedding.weight.grad)==0
    path=tmp_path/'x.pt';torch.save(local.state_dict(),path)
    assert digest_state(torch.load(path,weights_only=True))==digest_state(local.state_dict())


def test_raw_mae_and_outer_pinball_scaling():
    y=torch.zeros(2,6);pred=torch.ones(2,6);q=torch.stack((pred-2,pred,pred+2),-1)
    loss,mae,tail=loss_parts({'median':pred,'quantiles':q},y,2.)
    assert mae.item()==1 and loss.item()==pytest.approx((1+.25*tail.item())/2)
    assert lr_at(0,100)==pytest.approx(3e-4) and lr_at(6000,100)==pytest.approx(3e-6)


def test_outer_pinball_does_not_update_median_representation():
    torch.set_num_threads(1);h,t,y=samples();c=fit_volatility_calibration(h,t,y,10.,[3.]*6)
    model=VolatilityPriceTransformer(c,'local').eval()
    with torch.no_grad():model.backbone.readout.weight.normal_(0.,.1)
    out=model(torch.tensor(h),torch.tensor(t));_,_,tail=loss_parts(out,torch.tensor(y),1.)
    tail.backward()
    assert model.width_head.weight.grad is not None and torch.count_nonzero(model.width_head.weight.grad)>0
    for p in list(model.backbone.parameters())+list(model.vol_embedding.parameters()):
        assert p.grad is None or torch.count_nonzero(p.grad)==0
    model.zero_grad(set_to_none=True)
    out=model(torch.tensor(h),torch.tensor(t));_,point,_=loss_parts(out,torch.tensor(y),1.)
    point.backward()
    assert torch.count_nonzero(model.backbone.readout.weight.grad)>0
    assert torch.count_nonzero(model.backbone.input_embedding.weight.grad)>0
