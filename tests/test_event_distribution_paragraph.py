"""Synthetic tests of paragraph event rebinding and matched padding."""
import tempfile
import unittest
import copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from scripts.prepare_event_distribution_paragraph import construct,digest_ids,UNKNOWN
from scripts.prepare_event_distribution_inputs import build_chunk_batch
from scripts.run_event_distribution_paragraph import load_events,forward_event,replay,weighted_parts,arm_spec
from model.event_distribution_fusion import DistributionPriceTransformer,JointEarlyFusion

class ParagraphEventsTest(unittest.TestCase):
    def test_three_fixed_arms_have_unique_names_and_tracking_ids(self):
        arms=[arm_spec('Metadata',1),arm_spec('Text',1),arm_spec('Text',32)]
        self.assertEqual([x[0] for x in arms],['Metadata','TextNative','TextStd32'])
        self.assertEqual([x[1] for x in arms],['ep170met','ep170tn1','ep170ts2'])
        self.assertEqual(len(set(x[1] for x in arms)),3)
        with self.assertRaises(ValueError):arm_spec('Metadata',32)

    def fixture(self):
        n=171;ids=np.array([f'event{i}' for i in range(170)]+[UNKNOWN]);old={}
        old['event_ids']=ids;old['release_instants']=np.array([f'{2000+i//12:04d}-{1+i%12:02d}-01T10:00:00Z' for i in range(n)])
        old['history']=np.arange(n*4*35,dtype=np.float32).reshape(n,4,35);old['minutes']=np.zeros((n,35),np.float32)
        old['targets_bp']=np.arange(n*6,dtype=np.float32).reshape(n,6);old['metadata']=np.arange(n*15,dtype=np.float32).reshape(n,15)
        old['weights']=np.ones(n,np.float32);old['current_age']=np.zeros(n,np.float32);old['past_age']=np.zeros(n,np.float32)
        old['donor_indices']=np.array([-1]+[0]*(n-1),dtype=np.int64)
        old['fit_indices']=np.arange(114);old['dev_indices']=np.arange(114,171)
        offsets=np.r_[0,np.arange(1,170),5359].astype('int64');bank=np.zeros((5420,1024),np.float32);bank[:,0]=1
        para={'event_ids':ids[:170][::-1],'doc_offsets':offsets,'chunk_embeddings':bank,
              'chunk_content_token_counts':np.ones(5420,dtype='int64'),'paragraph_chunk_offsets':np.arange(5360,dtype='int64'),
              'doc_content_token_counts':np.diff(offsets)}
        return old,para

    def make(self,old,para):
        with patch('scripts.prepare_event_distribution_paragraph.FIT_IDS',digest_ids(old['event_ids'][old['fit_indices']])),patch('scripts.prepare_event_distribution_paragraph.DEV_IDS',digest_ids(old['event_ids'][old['dev_indices']])):
            return construct(old,para)

    def test_exact_rows_donors_and_partial_exclusion(self):
        old,para=self.fixture();out,proof=self.make(old,para)
        for key in ('history','minutes','targets_bp','metadata','weights','current_age','past_age','event_ids','release_instants'):
            np.testing.assert_array_equal(out[key],old[key][:170])
        self.assertEqual((len(out['fit_indices']),len(out['dev_indices']),len(out['chunk_embeddings'])),(114,56,5359))
        self.assertEqual(proof['partial_chunks_excluded'],61);self.assertTrue(proof['donor_ids_unchanged'])
        self.assertTrue(np.array_equal(out['donor_indices'],old['donor_indices'][:170]))
        with tempfile.TemporaryDirectory() as td:
            file=Path(td)/'prepared.npz';np.savez_compressed(file,**out)
            loaded=load_events(file);np.testing.assert_array_equal(loaded['event_ids'],out['event_ids'])
        data=build_chunk_batch(out['chunk_embeddings'],out['doc_offsets'],out['donor_indices'],out['current_age'],out['past_age'],np.array([168,169]))
        self.assertEqual(data[0][0].shape[:2],data[0][1].shape)
        self.assertEqual(data[1][0].shape[:2],data[1][1].shape)

    def test_excluded_donor_or_malformed_paragraph_bank_rejected(self):
        old,para=self.fixture();old['donor_indices'][4]=170
        with self.assertRaises(ValueError):self.make(old,para)
        old,para=self.fixture();para['chunk_content_token_counts'][0]=1025
        with self.assertRaises(ValueError):self.make(old,para)
        old,para=self.fixture();para['event_ids'][0]=UNKNOWN
        with self.assertRaises(ValueError):self.make(old,para)

    def test_metadata_null_keeps_slot_age_order_and_trains_new_parameters(self):
        torch.manual_seed(3)
        base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        model=JointEarlyFusion([1]*6,foundation=base)
        embedding=torch.randn(2,3,1024);padding=torch.tensor([[False,False,True],[False,True,True]])
        age=torch.tensor([[1.,1.,0.],[2.,0.,0.]])
        control=model._text_tokens(embedding,padding,age,1,True)
        zero=model._text_tokens(torch.zeros_like(embedding),padding,age,1,False)
        torch.testing.assert_close(control,zero,rtol=0,atol=0)
        control.sum().backward()
        self.assertTrue(any(p.grad is not None for p in model.text_projection.parameters()))
        self.assertTrue(all(p.grad is None for p in model.price.parameters()))

    def test_metadata_scale_one_and_32_two_step_optimizer_trajectory_exact(self):
        torch.manual_seed(5)
        base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        one=JointEarlyFusion([1]*6,foundation=base);scaled=copy.deepcopy(one)
        opts=[torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001,weight_decay=.01) for m in (one,scaled)]
        rng=np.random.default_rng(7)
        d={'history':rng.normal(size=(2,4,35)).astype('float32'),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
           'metadata':rng.normal(size=(2,15)).astype('float32'),'chunk_embeddings':rng.normal(size=(3,1024)).astype('float32'),
           'doc_offsets':np.array([0,2,3]),'donor_indices':np.array([-1,0]),'current_age':np.array([0,1],dtype='float32'),'past_age':np.array([0,2],dtype='float32')}
        ix=np.array([0,1]);device=torch.device('cpu');x=torch.tensor(d['history']);t=torch.tensor(d['minutes'])
        for _ in range(2):
            outputs=[]
            for model,opt,semantic_scale in zip((one,scaled),opts,(1,32)):
                opt.zero_grad(set_to_none=True)
                pred=forward_event(model,d,ix,device,1.,True,semantic_scale);rep=replay(model,x,t)
                loss=weighted_parts(pred,torch.ones(2,6),torch.ones(2),[3,5],1.)[0]+weighted_parts(rep,torch.ones(2,6),torch.ones(2),list(range(6)),1.)[0]
                loss.backward();outputs.append((pred,loss))
            for key in ('median','quantiles'):torch.testing.assert_close(outputs[0][0][key],outputs[1][0][key],atol=0,rtol=0)
            torch.testing.assert_close(outputs[0][1],outputs[1][1],atol=0,rtol=0)
            for a,b in zip(one.parameters(),scaled.parameters()):
                self.assertEqual(a.grad is None,b.grad is None)
                if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
            for opt in opts:opt.step()
            for a,b in zip(one.state_dict().values(),scaled.state_dict().values()):torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_zero_candidate_distribution_equals_price_reference(self):
        torch.manual_seed(7)
        base=DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        model=JointEarlyFusion([1]*6,foundation=base).eval();rng=np.random.default_rng(4)
        d={'history':rng.normal(size=(2,4,35)).astype('float32'),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(2,1)),
           'metadata':rng.normal(size=(2,15)).astype('float32'),'chunk_embeddings':rng.normal(size=(2,1024)).astype('float32'),
           'doc_offsets':np.array([0,1,2]),'donor_indices':np.array([-1,0]),'current_age':np.zeros(2,dtype='float32'),'past_age':np.array([0,1],dtype='float32')}
        reference=model.price_only(torch.tensor(d['history']),torch.tensor(d['minutes']))
        for meta,scale in ((True,1),(False,1),(False,32)):
            output=forward_event(model,d,np.array([0,1]),torch.device('cpu'),1.,meta,scale)
            torch.testing.assert_close(output['median'],reference['median'],atol=0,rtol=0)
            torch.testing.assert_close(output['quantiles'],reference['quantiles'],atol=0,rtol=0)

if __name__=='__main__':unittest.main()
