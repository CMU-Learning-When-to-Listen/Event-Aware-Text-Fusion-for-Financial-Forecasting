import copy
import numpy as np
import pytest
import torch
from model.volatility_innovation import (step_volatility,fit_volatility_calibration,VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual)

torch.set_num_threads(1)

def fixture():
    rng=np.random.default_rng(3);h=rng.normal(size=(4,4,35)).astype('float32');t=np.tile(np.arange(35,dtype='float32')*5,(4,1));y=rng.normal(size=(4,6)).astype('float32')*10
    return h,t,fit_volatility_calibration(h,t,y,10.,[5,6,7,8,9,10])

def test_causal_step_volatility_excludes_overnight_and_fit_calibration():
    h,t,c=fixture();t[:,18:]+=1000
    base=step_volatility(torch.tensor(h),torch.tensor(t));h2=h.copy();h2[:,3,18:]+=9999
    torch.testing.assert_close(base,step_volatility(torch.tensor(h2),torch.tensor(t)),rtol=1e-4,atol=1e-4)
    c=fit_volatility_calibration(h,t,np.ones((4,6)),10.,np.ones(6))
    assert c['vol_floor']>0 and c['vol_reference']>0
    assert np.asarray(c['width_scales']['local']).shape==(6,2) and np.min(c['width_scales']['global'])>0
    with pytest.raises(ValueError):step_volatility(torch.tensor(h),torch.tensor(t)*2)

def test_price_shared_initial_parameters_zero_median_and_detached_width():
    h,t,c=fixture();torch.manual_seed(42);a=VolatilityPriceTransformer(c,'global');torch.manual_seed(42);b=VolatilityPriceTransformer(c,'local')
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    out=b(torch.tensor(h),torch.tensor(t));assert torch.equal(out['median'],torch.zeros_like(out['median']))
    assert out['unit_scale'].shape==(4,6) and torch.all(torch.diff(out['quantiles'],dim=-1)>0)
    (out['quantiles'][...,2]-out['median']).sum().backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in b.backbone.parameters()) and b.width_head.weight.grad is not None

def test_semantic_exact_null_after_update_and_frozen_reference():
    h,t,c=fixture();price=VolatilityPriceTransformer(c,'local').eval();meta=EventMetadataResidual().eval();text=SemanticInnovationResidual().eval()
    for module in (price,meta):
        for p in module.parameters():p.requires_grad_(False)
    d=price(torch.tensor(h),torch.tensor(t));metadata=torch.randn(4,15);ref=meta(d,metadata)
    cur=torch.randn(4,3,1024);past=torch.randn(4,2,1024);cm=torch.tensor([[False,False,False],[False,False,True],[False,True,True],[False,False,False]]);pm=torch.tensor([[False,True],[True,True],[False,False],[False,True]])
    ca=torch.ones(4,3);pa=torch.ones(4,2)
    def call(cu,pr,**kw):return text(ref,metadata,cu,cm,pr,pm,ca,pa,**kw)
    for step in range(2):
        null=call(torch.zeros_like(cur),torch.zeros_like(past));flag=call(cur,past,metadata_only=True)
        for k in ('median','quantiles'):
            assert torch.equal(null[k],ref[k]) and torch.equal(flag[k],ref[k])
        if step==0:
            opt=torch.optim.AdamW(text.parameters(),lr=.01);opt.zero_grad();out=call(cur,past);loss=(out['median']-torch.arange(4)[:,None]).square().mean();loss.backward();opt.step()
    assert all(p.grad is None for module in (price,meta) for p in module.parameters())
    assert torch.all(torch.diff(call(cur,past)['quantiles'],dim=-1)>=0)

def test_metadata_and_text_location_unbounded_and_width_detached():
    h,t,c=fixture();p=VolatilityPriceTransformer(c).eval();meta=EventMetadataResidual().eval();x=p(torch.tensor(h),torch.tensor(t));md=torch.randn(4,15)
    with torch.no_grad():meta.location.bias.fill_(100.)
    out=meta(x,md);assert ((out['median']-x['median'])/x['unit_scale']>99).all()
    meta.zero_grad();(out['quantiles'][...,2]-out['median']).sum().backward()
    assert all(z.grad is None or torch.count_nonzero(z.grad)==0 for z in meta.features.parameters()) and meta.width.weight.grad is not None

def test_semantic_unbounded_and_width_features_detached():
    h,t,c=fixture();price=VolatilityPriceTransformer(c).eval();meta=EventMetadataResidual().eval();semantic=SemanticInnovationResidual().eval()
    d=meta(price(torch.tensor(h),torch.tensor(t)),torch.randn(4,15));md=torch.randn(4,15)
    cur=torch.randn(4,2,1024);past=torch.randn(4,1,1024);cm=torch.zeros(4,2,dtype=torch.bool);pm=torch.zeros(4,1,dtype=torch.bool);ca=torch.zeros(4,2);pa=torch.zeros(4,1)
    with torch.no_grad():
        semantic.location.weight.zero_();semantic.location.weight[0,0]=10000.
    result=semantic(d,md,cur,cm,past,pm,ca,pa)
    assert ((result['median']-d['median']).abs()/d['unit_scale']).max()>10
    semantic.zero_grad();(result['quantiles'][...,2]-result['median']).sum().backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in semantic.blocks.parameters())
    assert semantic.width.weight.grad is not None

def test_null_exact_with_cpu_bfloat16_autocast():
    h,t,c=fixture();price=VolatilityPriceTransformer(c).eval();meta=EventMetadataResidual().eval();semantic=SemanticInnovationResidual().eval()
    with torch.no_grad():semantic.location.weight.normal_();semantic.width.weight.normal_()
    md=torch.randn(4,15);cur=torch.randn(4,2,1024);past=torch.randn(4,1,1024);cm=torch.zeros(4,2,dtype=torch.bool);pm=torch.zeros(4,1,dtype=torch.bool)
    enabled=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
            ref=meta(price(torch.tensor(h),torch.tensor(t)),md)
            null=semantic(ref,md,cur,cm,past,pm,torch.zeros(4,2),torch.zeros(4,1),metadata_only=True)
        assert torch.equal(null['median'],ref['median']) and torch.equal(null['quantiles'],ref['quantiles'])
    finally:torch.backends.mha.set_fastpath_enabled(enabled)
