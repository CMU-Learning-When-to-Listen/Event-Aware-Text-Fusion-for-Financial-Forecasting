"""Causal volatility conditioning and exact-null semantic residuals.

All prices and forecasts are in basis points. Calibration must be fit solely on
permitted training windows; padding masks use True for absent text slots.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model.prediction_token_transformer import PredictionTokenTransformer
from model.event_distribution_fusion import sinusoidal


def step_volatility(history, minutes):
    """Close-step RMS on adjacent five-minute pairs; exclude overnight gaps."""
    if history.ndim != 3 or history.shape[1:] != (4, 35) or minutes.shape != (len(history),35):
        raise ValueError('expected history [B,4,35] and minute offsets [B,35]')
    history, minutes = history.float(), minutes.float()
    if not torch.isfinite(history).all() or not torch.isfinite(minutes).all():
        raise ValueError('nonfinite price input')
    mask = (minutes[:,1:] - minutes[:,:-1]) == 5
    counts = mask.sum(1)
    if (counts == 0).any(): raise ValueError('no consecutive five-minute price pairs')
    delta = history[:,3,1:] - history[:,3,:-1]
    return ((delta.square() * mask).sum(1) / counts).sqrt()


def fit_volatility_calibration(raw_history, minutes, targets, input_scale, target_scales, eps=1e-6):
    """Fit floor, reference and q10/q90 starting half-widths on fit data only."""
    h=np.asarray(raw_history,dtype=np.float64); t=np.asarray(minutes,dtype=np.float64)
    y=np.asarray(targets,dtype=np.float64); scales=np.asarray(target_scales,dtype=np.float64)
    if h.ndim!=3 or h.shape[1:]!=(4,35) or t.shape!=(len(h),35) or not np.isfinite(h).all() or not np.isfinite(t).all() or y.shape != (len(h),6) or not np.isfinite(y).all() or not np.isfinite(input_scale) or input_scale<=0 or scales.shape!=(6,) or not np.isfinite(scales).all() or (scales<=0).any() or eps<=0:
        raise ValueError('invalid training calibration inputs')
    mask=np.diff(t,axis=1)==5
    if (mask.sum(1)==0).any():raise ValueError('no consecutive five-minute price pairs')
    vol=np.sqrt((np.diff(h[:,3,:],axis=1)**2*mask).sum(1)/mask.sum(1))
    floor=max(float(np.quantile(vol,.1)),eps);ref=max(float(np.median(vol)),eps)
    widths={}
    for name,ratio in [('global',np.ones(len(vol))),('local',np.maximum(vol,floor)/ref)]:
        q=np.quantile(y/ratio[:,None],[.1,.9],axis=0)
        widths[name]=np.maximum(np.stack((-q[0],q[1]),axis=-1),eps).tolist()
    return {'input_scale':float(input_scale),'target_scales':scales.tolist(),'vol_floor':floor,'vol_reference':ref,'width_scales':widths}


def _validate(cal, mode):
    if mode not in ('global','local'): raise ValueError('mode must be global or local')
    v=torch.as_tensor(cal['target_scales'],dtype=torch.float32);w=torch.as_tensor(cal['width_scales'][mode],dtype=torch.float32)
    s=float(cal['input_scale']);floor=float(cal['vol_floor']);ref=float(cal['vol_reference'])
    if v.shape!=(6,) or w.shape!=(6,2) or not torch.isfinite(v).all() or not torch.isfinite(w).all() or (v<=0).any() or (w<=0).any() or not all(math.isfinite(x) and x>0 for x in (s,floor,ref)):
        raise ValueError('invalid calibration')
    return v,w,s,floor,ref


class VolatilityPriceTransformer(nn.Module):
    def __init__(self, calibration, mode='global'):
        super().__init__();target,width,inscale,floor,ref=_validate(calibration,mode);self.mode=mode
        self.register_buffer('target_scales',target);self.register_buffer('width_scales',width)
        self.register_buffer('input_scale',torch.tensor(inscale));self.register_buffer('vol_floor',torch.tensor(floor));self.register_buffer('vol_reference',torch.tensor(ref))
        self.backbone=PredictionTokenTransformer(d_model=128,depth=4,nhead=4,dim_feedforward=512,dropout=.1)
        self.vol_embedding=nn.Linear(1,128,bias=False);self.width_head=nn.Linear(128,2)
        nn.init.zeros_(self.backbone.readout.weight);nn.init.zeros_(self.backbone.readout.bias)
        nn.init.zeros_(self.width_head.weight);nn.init.zeros_(self.width_head.bias)

    def forward(self,raw_history,minutes):
        vol=step_volatility(raw_history,minutes)
        ratio=torch.ones_like(vol) if self.mode=='global' else vol.clamp_min(self.vol_floor)/self.vol_reference
        b=len(raw_history);x=raw_history.float()/(self.input_scale*ratio[:,None,None]); backbone=self.backbone
        condition=self.vol_embedding(ratio.log().unsqueeze(-1)).unsqueeze(1)
        past=backbone.input_embedding(x.transpose(1,2))+backbone.time_embedding(minutes).to(x.dtype)+condition
        future=backbone.prediction_token.expand(b,6,-1)+backbone.time_embedding(backbone.future_minutes).to(x.dtype).unsqueeze(0)+condition
        hidden=torch.cat((past,future),1);mask=backbone.attention_mask(35,6,hidden.device)
        for layer in backbone.layers:hidden=layer(hidden,src_mask=mask)
        hidden=backbone.final_norm(hidden)[:,35:];unit=self.target_scales[None,:]*ratio[:,None]
        median=backbone.readout(hidden).squeeze(-1)*unit
        widths=F.softplus(self.width_head(hidden.detach()))/math.log(2.)*self.width_scales[None,:,:]*ratio[:,None,None]
        return {'median':median,'quantiles':torch.stack((median-widths[...,0],median,median+widths[...,1]),-1),'price_hidden':hidden,'scale_ratio':ratio,'unit_scale':unit}


def _adjust(reference,delta,log_width):
    """Residual arithmetic preserves reference bitwise when both deltas are zero."""
    m=reference['median'];q=reference['quantiles']; factor=torch.exp(log_width.clamp(-10,10))
    lo=m-q[...,0];hi=q[...,2]-m
    result=dict(reference);result['median']=m+delta
    result['quantiles']=torch.stack((q[...,0]+delta-lo*(factor[...,0]-1),q[...,1]+delta,q[...,2]+delta+hi*(factor[...,1]-1)),-1)
    return result


class EventMetadataResidual(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Linear(143,128),nn.GELU(),nn.Linear(128,128),nn.GELU())
        self.location=nn.Linear(128,1);self.width=nn.Linear(128,2)
        nn.init.zeros_(self.location.weight);nn.init.zeros_(self.location.bias);nn.init.zeros_(self.width.weight);nn.init.zeros_(self.width.bias)
    def forward(self,price_result,metadata):
        hidden=price_result['price_hidden'];b=hidden.shape[0]
        if hidden.shape!=(b,6,128) or metadata.shape!=(b,15):raise ValueError('invalid metadata inputs')
        f=self.features(torch.cat((hidden,metadata[:,None,:].expand(-1,6,-1)),-1))
        return _adjust(price_result,self.location(f).squeeze(-1)*price_result['unit_scale'],self.width(f.detach()))


class _CrossBlock(nn.Module):
    def __init__(self):
        super().__init__();self.attn=nn.MultiheadAttention(128,4,dropout=0.,batch_first=True);self.norm1=nn.LayerNorm(128);self.norm2=nn.LayerNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128))
    def forward(self,q,bank,padding):
        q=self.norm1(q+self.attn(q,bank,bank,key_padding_mask=padding,need_weights=False)[0]);return self.norm2(q+self.ff(q))


class SemanticInnovationResidual(nn.Module):
    def __init__(self):
        super().__init__();self.projection=nn.Linear(1024,128);self.modality_norm=nn.LayerNorm(128)
        self.source=nn.Embedding(5,128);self.order=nn.Linear(128,128,bias=False);self.age=nn.Linear(128,128,bias=False)
        self.metadata=nn.Linear(15,128);self.blocks=nn.ModuleList([_CrossBlock(),_CrossBlock()])
        self.location=nn.Linear(128,1,bias=False);self.width=nn.Linear(128,2)
        nn.init.zeros_(self.location.weight);nn.init.zeros_(self.width.weight);nn.init.zeros_(self.width.bias)

    def _features(self,price_hidden,metadata,current,current_mask,current_age,past,past_mask,past_age):
        b=current.shape[0]
        def validate(x,m,a):
            if x.ndim!=3 or x.shape[0]!=b or x.shape[2]!=1024 or m.shape!=x.shape[:2] or m.dtype!=torch.bool or a.shape!=m.shape:raise ValueError('invalid semantic input')
            if not torch.isfinite(x.masked_fill(m.unsqueeze(-1),0)).all() or not torch.isfinite(a.masked_fill(m,0)).all() or (a.masked_fill(m,0)<0).any():raise ValueError('invalid semantic values')
        validate(current,current_mask,current_age);validate(past,past_mask,past_age)
        def make(x,mask,age,source):
            x=x.masked_fill(mask.unsqueeze(-1),0);age=age.masked_fill(mask,0);n=x.shape[1]
            enc=self.modality_norm(self.projection(x)); order=torch.arange(n,device=x.device,dtype=torch.float32).expand(b,-1)
            bank=enc+self.source.weight[source]+self.order(sinusoidal(order,128)).to(enc.dtype)+self.age(sinusoidal(age,128)).to(enc.dtype)
            denom=(~mask).sum(1).clamp_min(1).to(x.dtype).unsqueeze(-1); pooled=x.sum(1)/denom
            return bank,pooled
        c,cp=make(current,current_mask,current_age,0);p,pp=make(past,past_mask,past_age,1)
        pooled=torch.stack((cp,pp,cp-pp),1);anchors=self.modality_norm(self.projection(pooled))+self.source.weight[2:5].unsqueeze(0)
        bank=torch.cat((c,p,anchors),1);padding=torch.cat((current_mask,past_mask,torch.zeros((b,3),dtype=torch.bool,device=current.device)),1)
        q=price_hidden+self.metadata(metadata).unsqueeze(1)
        for layer in self.blocks:q=layer(q,bank,padding)
        return q

    def forward(self,metadata_result,metadata,current,current_mask,past,past_mask,current_age,past_age,metadata_only=False):
        if metadata_only:current=torch.zeros_like(current);past=torch.zeros_like(past)
        h=metadata_result['price_hidden'];b=h.shape[0]
        if h.shape!=(b,6,128) or metadata.shape!=(b,15):raise ValueError('invalid semantic reference')
        real=self._features(h,metadata,current,current_mask,current_age,past,past_mask,past_age)
        null=self._features(h,metadata,torch.zeros_like(current),current_mask,current_age,torch.zeros_like(past),past_mask,past_age)
        difference=real-null
        return _adjust(metadata_result,self.location(difference).squeeze(-1)*metadata_result['unit_scale'],self.width(difference.detach())-self.width(torch.zeros_like(difference)))
