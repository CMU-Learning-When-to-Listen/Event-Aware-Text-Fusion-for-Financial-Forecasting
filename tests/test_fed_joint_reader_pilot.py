import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from scripts.run_fed_joint_reader_pilot import chronological_split, design, objective, fit_head, PriceResidual


def test_head_chronology_rejects_backbone_selection_support_and_purges():
    rows = []
    supports = []
    for year, count in [(2017,21),(2018,12)]:
        for i in range(count):
            date = pd.Timestamp(f'{year}-02-01',tz='America/New_York')+pd.Timedelta(days=i)
            rows.append(dict(event_id=str(len(rows)),market_et=date.isoformat()))
            supports.append({date.tz_convert('UTC').value})
    # One dev event carries a pre2018 observed bar: exclude it.
    supports[21].add(pd.Timestamp('2017-12-29',tz='UTC').value)
    # One fit event shares another dev event's support: purge it.
    supports[0].update(supports[22])
    fit, dev, report = chronological_split(rows,supports)
    assert 0 not in fit and 21 not in dev
    assert report['fit_purged_documents'] == 1 and report['dev_boundary_excluded_documents'] == 1
    assert len(fit)==20 and len(dev)==11


def test_language_interventions_preserve_receiving_metadata_and_use_source_age():
    rows = [dict(market_et='2020-01-28T14:00-05:00',text_cutoff_utc='2020-01-28T19:00Z'),
            dict(market_et='2020-01-29T14:00-05:00',text_cutoff_utc='2020-01-29T19:00Z')]
    data = dict(rows=rows,metadata=np.array([[1.,2.],[3.,4.]],dtype=np.float32),
        ages=np.array([5.,5.]),pooled=np.stack([np.ones(1024),np.ones(1024)*2]).astype(np.float32),
        chunks=[np.ones((2,1024),dtype=np.float32),np.ones((1,1024),dtype=np.float32)*2])
    # Real runner has15 metadata features; pad this compact fixture to match it.
    data['metadata']=np.pad(data['metadata'],((0,0),(0,13)))
    scaler=StandardScaler().fit(data['metadata'])
    true=design(data,[1],scaler)
    removed=design(data,[1],scaler,remove_language=True)
    donor=design(data,[1],scaler,content_ids=[0])
    torch.testing.assert_close(true['pooled'][:,1024:],donor['pooled'][:,1024:])
    torch.testing.assert_close(true['pooled'][:,1024:],removed['pooled'][:,1024:])
    assert removed['pooled'][:,:1024].count_nonzero()==0
    assert donor['available'].sum()==2 and donor['age'][0,0]==1445
    assert true['age'][0,0]==5


def test_equal_instant_objective_and_zero_update_final_fit(tmp_path):
    pred=torch.zeros(3,6); truth=torch.tensor([[1.,1.],[1.,1.],[5.,5.]])
    # Two documents at one instant get half weight each.
    w=torch.tensor([.5,.5,1.])
    assert objective(pred,truth,w)==3
    model=PriceResidual();q=torch.randn(3,6,128)
    base=torch.randn(3,6)
    fitted, trace=fit_head(model,'PriceOnly',(q,base,{},truth,w),None,20.,tmp_path/'trace.json',updates=0)
    assert trace['completed_updates']==0 and trace['examples_seen']==0
    assert torch.count_nonzero(fitted(q))==0
