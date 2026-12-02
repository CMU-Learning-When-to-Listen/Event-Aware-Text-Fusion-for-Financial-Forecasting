import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np
import pytest
from scripts import score_volatility_semantics as s


def sample():
    ids=np.array([f'e{i:03}' for i in range(142)])
    times=np.array([f'2020-{i//28+1:02}-{i%28+1:02}T12:00:00Z' for i in range(142)])
    d={'event_ids':ids,'release_instants':times,'weights':np.ones(142)}
    for arm in (*s.ARMS,*s.RISK_INITIALS):
        p=np.zeros((142,6));d[arm]=p;d[arm+'_quantiles']=np.stack((p-1,p,p+1),axis=-1)
    return d


def test_metrics_are_paired_and_zero_equality_is_algebraic():
    d=sample(); s.check_prediction_arrays(d)
    y=np.full((142,6),2.)
    constants={'Persistence':np.zeros(6),'FullPriceMedian':np.zeros(6),'EventWeightedMedian':np.zeros(6)}
    m,p,decision,risk=s.score_metrics(y,d,constants)
    assert m['Metadata']['mae_20_30_bp']==2
    assert m['Metadata']['pinball_mean_all6_bp']==pytest.approx((.1*3+.5*2+.9*1)/3)
    assert m['Metadata']['coverage80_all6']==0
    assert risk['LocalPrice_vs_LocalInitial']['5']['ci95_bp']==[0.,0.]
    assert risk['Text_vs_Metadata']['10']['gain_bp']==0
    assert p['Text_vs_Metadata']['5']['ci95_bp']==[0.,0.]
    assert p['Text_vs_Metadata']['10']['ci95_bp']==[0.,0.]
    assert decision['text_metadata_predictions_exactly_equal']
    assert not decision['passes_5pct_and_both_ci_lower_above_zero']
    d['Text']=np.ones((142,6));d['Text_quantiles']=np.stack((d['Text']-1,d['Text'],d['Text']+1),axis=-1)
    m,p,decision,risk=s.score_metrics(y,d,constants)
    assert p['Text_vs_Metadata']['5']['gain_bp']==1
    assert decision['passes_5pct_and_both_ci_lower_above_zero']
    assert not decision['text_metadata_predictions_exactly_equal']


def test_weights_and_quantiles_validate():
    d=sample();d['weights'][0]=.5
    with pytest.raises(ValueError):s.check_prediction_arrays(d)
    d=sample();d['Text_quantiles'][0,0,1]=1
    with pytest.raises(ValueError):s.check_prediction_arrays(d)


def test_score_receipt_gate_precedes_any_label_access(tmp_path):
    a=SimpleNamespace(freeze=tmp_path/'freeze.json',freeze_sha256='f'*64,event_audit=tmp_path/'audit',predictions=tmp_path/'predictions',predictions_receipt_sha256='a'*64,labels=tmp_path/'labels.npz',out=tmp_path/'score',code_commit='c'*40)
    with mock.patch.object(s,'checked_freeze',return_value=({},{})), mock.patch.object(s,'checked_prediction_receipt',side_effect=ValueError('bad receipt')), mock.patch.object(s,'pin') as pin:
        with pytest.raises(ValueError,match='bad receipt'):s.score(a)
        pin.assert_not_called()
    assert not (tmp_path/'development-scoring-started.json').exists()


def test_complete_receipt_and_marker_precede_labels(tmp_path):
    pred=tmp_path/'predictions';pred.mkdir();d=sample();np.savez_compressed(pred/'predictions.npz',**d)
    labels=tmp_path/'labels.npz';np.savez_compressed(labels,event_ids=np.array([f'e{i:03}' for i in range(149)]),truth=np.full((149,6),2.))
    a=SimpleNamespace(freeze=tmp_path/'freeze.json',freeze_sha256='f'*64,event_audit=tmp_path/'audit',predictions=pred,predictions_receipt_sha256='a'*64,labels=labels,out=tmp_path/'score',code_commit='c'*40,price_manifest=None,full_returns=None,full_events=None)
    original_pin=s.pin; accessed=[]
    def checked_pin(path,digest):
        if path==labels:
            assert (tmp_path/'development-scoring-started.json').exists()
            assert (a.out/'scoring-started.json').exists()
            accessed.append(True)
        return original_pin(path,digest)
    constants={'Persistence':np.zeros(6),'FullPriceMedian':np.zeros(6),'EventWeightedMedian':np.zeros(6)}
    with mock.patch.object(s,'checked_freeze',return_value=({},{})), mock.patch.object(s,'checked_prediction_receipt',return_value={'prediction_sha256':s.sha(pred/'predictions.npz')}), mock.patch.object(s,'training_constants',return_value=constants), mock.patch.object(s,'LABELS_SHA',s.sha(labels)), mock.patch.object(s,'pin',side_effect=checked_pin):
        s.score(a)
        assert accessed==[True]
        result=json.loads((a.out/'metrics.json').read_text())
        assert result['documents']==142 and result['engineering_decision']['text_metadata_predictions_exactly_equal']
        with pytest.raises(ValueError):s.score(a)
        assert accessed==[True]


def test_initial_widths_use_frozen_calibration_and_causal_ratio():
    import torch
    calibration={'width_scales':{'local':[[i+1,i+2] for i in range(6)]}}
    zero,q=s.initial_quantiles(calibration,'local',torch.tensor([1.,2.]))
    assert torch.equal(zero,torch.zeros(2,6))
    factor=torch.nn.functional.softplus(torch.tensor(0.,dtype=torch.bfloat16))/np.log(2.)
    assert torch.equal(q[0,:,0],-factor.float()*torch.arange(1,7,dtype=torch.float32))
    assert torch.equal(q[1,:,2],factor.float()*2*torch.arange(2,8,dtype=torch.float32))


def test_initial_quantiles_match_actual_bfloat16_forward():
    import torch
    from model.volatility_innovation import VolatilityPriceTransformer
    calibration={'input_scale':2.,'target_scales':[1.]*6,'vol_floor':.1,'vol_reference':1.,'width_scales':{'global':[[1.,2.]]*6,'local':[[1.5,2.5]]*6}}
    torch.manual_seed(11)
    history=torch.randn(2,4,35);minutes=(5*torch.arange(-34,1,dtype=torch.float32)).repeat(2,1)
    was_enabled=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
    try:
        for mode in ('global','local'):
            model=VolatilityPriceTransformer(calibration,mode).eval()
            with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
                result=model(history,minutes)
                median,q=s.initial_quantiles(calibration,mode,result['scale_ratio'])
            assert torch.equal(median,result['median'])
            assert torch.equal(q,result['quantiles'])
    finally:
        torch.backends.mha.set_fastpath_enabled(was_enabled)
