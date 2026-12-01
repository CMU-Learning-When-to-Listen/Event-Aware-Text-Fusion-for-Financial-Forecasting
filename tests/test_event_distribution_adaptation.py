"""CPU tests for event adaptation loss, padding and fixed learning rates."""
import unittest
import numpy as np
import torch
from scripts.run_event_distribution_adaptation import weighted_parts,batch_chunks,forward_event,replay,lr_factor,RECIPE,tensor_state_digest,freeze_event_tail
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion

class EventAdaptationTest(unittest.TestCase):
    def test_tensor_fingerprint_ignores_serialization_order_and_catches_changes(self):
        state={'a':torch.tensor([1.,2.]),'b':torch.tensor(3)}
        self.assertEqual(tensor_state_digest(state),tensor_state_digest(dict(reversed(list(state.items())))))
        changed={k:v.clone() for k,v in state.items()};changed['a'][0]+=1
        self.assertNotEqual(tensor_state_digest(state),tensor_state_digest(changed))
    def test_event_weighted_point_and_pinball(self):
        median=torch.tensor([[0.,0.,0.,0.,0.,0.],[0.,0.,0.,2.,0.,2.]],requires_grad=True)
        truth=torch.tensor([[0.,0.,0.,1.,0.,1.],[0.,0.,0.,0.,0.,0.]])
        q=torch.stack([median-2,median,median+2],-1);w=torch.tensor([1.,.5])
        loss,point,tail=weighted_parts({'median':median,'quantiles':q},truth,w,[3,5],10.)
        self.assertAlmostEqual(float(point),4/3,places=6)
        self.assertAlmostEqual(float(tail),.2,places=6)
        self.assertAlmostEqual(float(loss),(4/3+.05)/10,places=6)
        loss.backward();self.assertTrue(torch.isfinite(median.grad).all())
    def test_same_ragged_slots_and_missing_prior(self):
        bank=np.arange(4096,dtype=np.float32).reshape(4,1024)
        d={'chunk_embeddings':bank,'doc_offsets':np.array([0,1,3,4]),'donor_indices':np.array([-1,0,-1]),'current_age':np.array([0.,1.,2.]),'past_age':np.array([0.,3.,0.])}
        (cur,cm,ca),(past,pm,pa)=batch_chunks(d,np.array([0,1]),torch.device('cpu'))
        self.assertEqual(cur.shape,(2,2,1024));self.assertEqual(past.shape,(2,1,1024))
        self.assertTrue(pm[0,0]);self.assertFalse(pm[1,0]);self.assertEqual(float(pa[1,0]),3.)
        self.assertTrue(torch.equal(past[1,0],torch.from_numpy(bank[0])))
        (_,_,_),(empty,mask,_)=batch_chunks(d,np.array([0,2]),torch.device('cpu'))
        self.assertEqual(empty.shape,(2,1,1024));self.assertTrue(mask.all())
    def test_early_fusion_zero_then_replay_gradients(self):
        torch.manual_seed(3);base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        model=JointEarlyFusion([1]*6,foundation=base);model.eval();rng=np.random.default_rng(2)
        d={'history':rng.normal(size=(2,4,35)).astype('float32'),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
           'metadata':rng.normal(size=(2,15)).astype('float32'),'chunk_embeddings':rng.normal(size=(2,1024)).astype('float32'),
           'doc_offsets':np.array([0,1,2]),'donor_indices':np.array([-1,0]),'current_age':np.zeros(2,dtype='float32'),'past_age':np.array([0,1],dtype='float32')}
        ix=np.array([0,1]);dev=torch.device('cpu');null=forward_event(model,d,ix,dev,1.,True);text=forward_event(model,d,ix,dev,1.,False)
        torch.testing.assert_close(null['median'],text['median'],atol=0,rtol=0)
        x=torch.tensor(d['history']);t=torch.tensor(d['minutes']);torch.testing.assert_close(null['median'],model.price_only(x,t)['median'],atol=0,rtol=0)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        for _ in range(2):
            optimizer.zero_grad();pred=forward_event(model,d,ix,dev,1.,False);rep=replay(model,x,t)
            loss=weighted_parts(pred,torch.ones(2,6),torch.ones(2),[3,5],1.)[0]+weighted_parts(rep,torch.ones(2,6),torch.ones(2),list(range(6)),1.)[0]
            loss.backward();optimizer.step()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.event_tail.parameters()))
        self.assertTrue(all(p.grad is None for p in model.price.parameters()))

    def test_warmup_and_cosine_schedule(self):
        total=800;self.assertAlmostEqual(lr_factor(1,total),.05);self.assertEqual(lr_factor(20,total),1.)
        self.assertAlmostEqual(lr_factor(800,total),.01)
        self.assertEqual(RECIPE['epochs']*4,total)

    def test_frozen_tail_receives_no_gradients_or_optimizer_updates(self):
        torch.manual_seed(3)
        base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        model=JointEarlyFusion([1]*6,foundation=base).train()
        tail=list(model.event_tail.parameters());tail_ids={id(p) for p in tail}
        self.assertTrue(all(p.requires_grad for p in tail))
        base_digest=tensor_state_digest(model.price.state_dict());tail_digest=tensor_state_digest(model.event_tail.state_dict())
        freeze_event_tail(model)
        self.assertTrue(all(not p.requires_grad for p in tail))
        new=[p for p in model.parameters() if p.requires_grad and id(p) not in tail_ids]
        optimizer=torch.optim.AdamW([{'params':tail,'lr':1e-4},{'params':new,'lr':1e-3}],weight_decay=.01)
        before=[p.detach().clone() for p in new]
        rng=np.random.default_rng(2)
        d={'history':rng.normal(size=(2,4,35)).astype('float32'),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
           'metadata':rng.normal(size=(2,15)).astype('float32'),'chunk_embeddings':rng.normal(size=(2,1024)).astype('float32'),
           'doc_offsets':np.array([0,1,2]),'donor_indices':np.array([-1,0]),'current_age':np.zeros(2,dtype='float32'),'past_age':np.array([0,1],dtype='float32')}
        x=torch.tensor(d['history']);t=torch.tensor(d['minutes']);ix=np.array([0,1]);device=torch.device('cpu')
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            event=forward_event(model,d,ix,device,1.,False);dense=replay(model,x,t)
            loss=weighted_parts(event,torch.ones(2,6),torch.ones(2),[3,5],1.)[0]+weighted_parts(dense,torch.ones(2,6),torch.ones(2),list(range(6)),1.)[0]
            loss.backward()
            self.assertTrue(all(p.grad is None for p in tail))
            self.assertTrue(all(p.grad is None for p in model.price.parameters()))
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in new))
            if _==1:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.text_projection.parameters()))
            optimizer.step()
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,new)))
        self.assertEqual(tail_digest,tensor_state_digest(model.event_tail.state_dict()))
        self.assertEqual(base_digest,tensor_state_digest(model.price.state_dict()))
if __name__=='__main__':unittest.main()
