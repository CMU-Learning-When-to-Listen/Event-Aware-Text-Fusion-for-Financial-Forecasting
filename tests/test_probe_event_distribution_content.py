"""Target-free content interventions preserve slots, masks and age semantics."""
import unittest
import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion
from scripts.probe_event_distribution_content import intervene,forward_condition,summarize,CONDITIONS

class ProbeEventDistributionContentTest(unittest.TestCase):
    def test_semantic_changes_do_not_mutate_inputs_masks_or_padded_slots(self):
        c=torch.arange(2*4*3).reshape(2,4,3).float();p=(100+torch.arange(2*3*3)).reshape(2,3,3).float()
        cm=torch.tensor([[False,True,False,False],[True,False,True,True]]);pm=torch.tensor([[False,False,True],[True,True,True]])
        oldc,oldp,oldcm,oldpm=c.clone(),p.clone(),cm.clone(),pm.clone()
        for condition in CONDITIONS:
            x,y=intervene(c,cm,p,pm,condition)
            self.assertTrue(torch.equal(c,oldc));self.assertTrue(torch.equal(p,oldp));self.assertTrue(torch.equal(cm,oldcm));self.assertTrue(torch.equal(pm,oldpm))
            self.assertTrue(torch.equal(x[cm],c[cm]));self.assertTrue(torch.equal(y[pm],p[pm]))
            if condition in ('all-zero','current-zero'):self.assertEqual(torch.count_nonzero(x[~cm]),0)
            if condition in ('all-zero','past-zero'):self.assertEqual(torch.count_nonzero(y[~pm]),0)
            if condition=='current-zero':self.assertTrue(torch.equal(y,p))
            if condition=='past-zero':self.assertTrue(torch.equal(x,c))
            if condition=='valid-chunk-order-reversed':
                self.assertTrue(torch.equal(x[0,torch.tensor([0,2,3])],c[0,torch.tensor([3,2,0])]))
                self.assertTrue(torch.equal(y[0,:2],p[0,:2].flip(0)))
    def test_forward_uses_same_masks_and_ages_and_zero_head_has_zero_change(self):
        torch.manual_seed(2);base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0);model=JointEarlyFusion([1]*6,foundation=base).eval()
        rng=np.random.default_rng(2);d={'history':rng.normal(size=(2,4,35)).astype('float32'),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
            'metadata':rng.normal(size=(2,15)).astype('float32'),'chunk_embeddings':rng.normal(size=(3,1024)).astype('float32'),'doc_offsets':np.array([0,2,3]),
            'donor_indices':np.array([-1,0]),'current_age':np.array([0.,1.],np.float32),'past_age':np.array([0.,2.],np.float32)}
        old={k:v.copy() for k,v in d.items()};outputs=[]
        with torch.no_grad():
            for condition in CONDITIONS:outputs.append(forward_condition(model,d,np.array([0,1]),torch.device('cpu'),1.,condition))
        for out in outputs[1:]:
            torch.testing.assert_close(out['median'],outputs[0]['median'],rtol=0,atol=0)
            torch.testing.assert_close(out['quantiles'],outputs[0]['quantiles'],rtol=0,atol=0)
        for k in old:np.testing.assert_array_equal(d[k],old[k])
        # A nonzero head must actually respond to semantic edits, while missing past stays unchanged.
        torch.manual_seed(17)
        with torch.no_grad():model.residual_head.weight.normal_(0,.05)
        with torch.no_grad():
            actual={c:forward_condition(model,d,np.array([0,1]),torch.device('cpu'),1.,c)['median'] for c in CONDITIONS}
        self.assertGreater(float((actual['real']-actual['current-zero']).abs().max()),1e-7)
        torch.testing.assert_close(actual['real'][0],actual['past-zero'][0],rtol=0,atol=0)
        self.assertGreater(float((actual['real'][1]-actual['past-zero'][1]).abs().max()),1e-7)
        self.assertGreater(float((actual['real']-actual['valid-chunk-order-reversed']).abs().max()),1e-7)
    def test_five_forwards_hold_nonsemantic_arguments_fixed(self):
        class Spy:
            def __init__(self):self.calls=[]
            def __call__(self,*args,**kwargs):
                self.calls.append(([x.clone() for x in args],dict(kwargs)))
                return {}
        d={'history':np.arange(280,dtype=np.float32).reshape(2,4,35),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
           'metadata':np.arange(30,dtype=np.float32).reshape(2,15),'chunk_embeddings':np.arange(3*1024,dtype=np.float32).reshape(3,1024),
           'doc_offsets':np.array([0,2,3]),'donor_indices':np.array([-1,0]),'current_age':np.array([1.,2.],np.float32),'past_age':np.array([0.,3.],np.float32)}
        spy=Spy()
        for condition in CONDITIONS:forward_condition(spy,d,np.array([0,1]),torch.device('cpu'),2.,condition)
        reference,kw=spy.calls[0]
        for actual,actual_kw in spy.calls[1:]:
            self.assertEqual(actual_kw,kw)
            for i in (0,1,2,4,6,7,8):torch.testing.assert_close(actual[i],reference[i],rtol=0,atol=0)
        self.assertFalse(torch.equal(spy.calls[0][0][3],spy.calls[1][0][3]))

    def test_summary_is_per_event_and_does_not_need_targets(self):
        real=np.zeros((3,6));alt=np.zeros((3,6));alt[:,3]=[0.,.02,.06];alt[:,5]=[0.,.02,.02]
        q=np.stack((real-1,real,real+1),-1);aq=q.copy();aq[:,[3,5],2]+=1
        m=summarize(real,alt,q,aq)
        self.assertAlmostEqual(m['mean_absolute_prediction_change_bp'],.02)
        self.assertAlmostEqual(m['fraction_documents_over_0_01bp'],2/3)
        self.assertAlmostEqual(m['mean_signed_80pct_width_change_bp'],1.)
        self.assertNotIn('mae',str(m).lower())
if __name__=='__main__':unittest.main()
