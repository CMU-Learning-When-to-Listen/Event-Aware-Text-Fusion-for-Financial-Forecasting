"""CPU checks for distribution training math and completed-epoch resume."""
import math
import unittest
from unittest.mock import patch
import torch
from scripts.run_event_distribution_training import loss_parts,lr_at,restore,RECIPE,auxiliary_quantiles,pinball
from model.event_distribution_fusion import DistributionPriceTransformer

class FoundationTrainingTest(unittest.TestCase):
    def test_loss_in_bp_and_gradient(self):
        med=torch.tensor([[0.,2.]],requires_grad=True)
        quantiles=torch.stack((med-2,med,med+2),dim=-1)
        out={'median':med,'quantiles':quantiles}
        loss,point,tails=loss_parts(out,torch.tensor([[1.,0.]]),10.)
        self.assertAlmostEqual(float(point),1.5)
        self.assertAlmostEqual(float(tails),.2,places=6)
        self.assertAlmostEqual(float(loss),.155,places=6)
        loss.backward();self.assertTrue(torch.isfinite(med.grad).all());self.assertGreater(float(med.grad.abs().sum()),0.)
    def test_auxiliary_detaches_representation_but_not_width_head(self):
        torch.manual_seed(3);model=DistributionPriceTransformer([2,3,4,5,6,7],d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        history=torch.randn(2,4,35);minutes=torch.arange(-170,5,5).repeat(2,1).float()
        output=model(history,minutes);detached=auxiliary_quantiles(model,output,'detached')
        torch.testing.assert_close(detached,output['quantiles'],rtol=0,atol=0)
        y=torch.randn(2,6);loss=(pinball(detached[...,0],y,.1)+pinball(detached[...,2],y,.9)).mean();loss.backward()
        self.assertGreater(float(model.width_head.weight.grad.abs().sum()),0.)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        model.zero_grad(set_to_none=True);output=model(history,minutes);quantiles=auxiliary_quantiles(model,output,'joint')
        (pinball(quantiles[...,0],y,.1)+pinball(quantiles[...,2],y,.9)).mean().backward()
        self.assertGreater(float(model.backbone.input_embedding.weight.grad.abs().sum()),0.)

    def test_cosine_boundaries(self):
        n=144244
        self.assertAlmostEqual(lr_at(0,n),3e-4)
        self.assertAlmostEqual(lr_at(60*n,n),3e-6)
        self.assertAlmostEqual(lr_at(30*n,n),3e-4*(.01+.99*.5))
    def test_restore_order_rng_optimizer_and_reject_mismatch(self):
        model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Dropout(.4),torch.nn.Linear(5,1));opt=torch.optim.AdamW(model.parameters(),lr=.001)
        gen=torch.Generator().manual_seed(5);n=7;order=torch.randperm(n,generator=gen);ident={'recipe':'fixed'};runtime={'device':'synthetic'}
        state={'identity':ident,'runtime':runtime,'epoch':1,'cursor':0,'examples':n,'updates':math.ceil(n/RECIPE['batch']),
               'model':model.state_dict(),'optimizer':opt.state_dict(),'next_order':order,'generator_state':gen.get_state(),
               'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':[]}
        with patch('torch.cuda.set_rng_state_all'):
            actual=restore(state,model,opt,gen,ident,runtime,n);self.assertTrue(torch.equal(actual,order))
            expected=torch.rand(5);gen_expected=torch.randperm(n,generator=gen)
            restore(state,model,opt,gen,ident,runtime,n)
            self.assertTrue(torch.equal(torch.rand(5),expected));self.assertTrue(torch.equal(torch.randperm(n,generator=gen),gen_expected))
            with self.assertRaises(ValueError):restore(state,model,opt,gen,{'recipe':'different'},runtime,n)
            state['next_order']=torch.zeros(n,dtype=torch.long)
            with self.assertRaises(ValueError):restore(state,model,opt,gen,ident,runtime,n)
if __name__=='__main__':unittest.main()
