"""Focused CPU tests for volatility-semantic event training and isolation."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from model.volatility_innovation import VolatilityPriceTransformer,EventMetadataResidual,SemanticInnovationResidual
from scripts.run_semantic_innovation import weighted_parts,null_check,forward,synthetic_event_data,batch,lr_factor,tensor_state_digest

class SemanticInnovationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        self.reference={'median':torch.zeros(2,6),'quantiles':torch.tensor([-2.,0.,2.]).view(1,1,3).expand(2,6,3).clone(),
            'price_hidden':torch.randn(2,6,128),'scale_ratio':torch.ones(2),'unit_scale':torch.ones(2,6)}
        self.meta=torch.randn(2,15);self.cur=torch.randn(2,2,1024);self.cm=torch.tensor([[False,False],[False,True]])
        self.past=torch.randn(2,1,1024);self.pm=torch.tensor([[True],[False]]);self.ca=torch.ones(2,2);self.pa=torch.ones(2,1)

    def test_metadata_tail_gradients_do_not_reach_location_or_features(self):
        model=EventMetadataResidual();out=model(self.reference,self.meta)
        _,point,tail=weighted_parts(out,torch.ones(2,6),torch.ones(2),list(range(6)),1.)
        tail.backward()
        self.assertTrue(model.width.weight.grad is not None and model.width.weight.grad.abs().sum()>0)
        self.assertTrue(model.location.weight.grad is None or torch.count_nonzero(model.location.weight.grad)==0)
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in model.features.parameters()))
        model.zero_grad(set_to_none=True);out=model(self.reference,self.meta)
        _,point,_=weighted_parts(out,torch.ones(2,6),torch.ones(2),list(range(6)),1.);point.backward()
        self.assertGreater(float(model.location.weight.grad.abs().sum()),0)

    def test_semantic_tail_gradients_isolate_semantic_features_and_location(self):
        model=SemanticInnovationResidual();torch.nn.init.normal_(model.location.weight,std=.01)
        out=model(self.reference,self.meta,self.cur,self.cm,self.past,self.pm,self.ca,self.pa)
        _,_,tail=weighted_parts(out,torch.ones(2,6),torch.ones(2),list(range(6)),1.);tail.backward()
        self.assertTrue(model.width.weight.grad is not None and model.width.weight.grad.abs().sum()>0)
        self.assertTrue(model.location.weight.grad is None or torch.count_nonzero(model.location.weight.grad)==0)
        for name,p in model.named_parameters():
            if not name.startswith('width.'):
                self.assertTrue(p.grad is None or torch.count_nonzero(p.grad)==0,name)

    def test_real_semantic_train_step_keeps_null_and_reference_unchanged(self):
        class FrozenPrice(torch.nn.Module):
            def __init__(self,ref):super().__init__();self.register_buffer('hidden',ref['price_hidden']);self.register_buffer('median',ref['median']);self.register_buffer('q',ref['quantiles'])
            def forward(self,x,t):return {'price_hidden':self.hidden,'median':self.median,'quantiles':self.q,'unit_scale':torch.ones(2,6),'scale_ratio':torch.ones(2)}
        price=FrozenPrice(self.reference);metadata=EventMetadataResidual().eval();text=SemanticInnovationResidual();price.requires_grad_(False);metadata.requires_grad_(False)
        d={'history':torch.zeros(2,4,35),'minutes':torch.arange(35).repeat(2,1)*5,'metadata':self.meta,'current':self.cur,'cmask':self.cm,
           'past':self.past,'pmask':self.pm,'cage':self.ca,'page':self.pa,'target':torch.ones(2,6),'weight':torch.ones(2)}
        original_price=tensor_state_digest(price.state_dict());original_meta=tensor_state_digest(metadata.state_dict())
        optimizer=torch.optim.AdamW(text.parameters(),lr=.001)
        for _ in range(2):
            optimizer.zero_grad();prediction=forward(price,metadata,text,d);loss,_,_=weighted_parts(prediction,d['target'],d['weight'],list(range(6)),1.);loss.backward();optimizer.step()
        null_check(price,metadata,text,d)
        self.assertEqual(original_price,tensor_state_digest(price.state_dict()));self.assertEqual(original_meta,tensor_state_digest(metadata.state_dict()))
        self.assertTrue(all(p.grad is None for p in metadata.parameters()))
        self.assertGreater(float(text.location.weight.abs().sum()),0)

    def test_synthetic_loader_never_reads_target_array(self):
        class Price(torch.nn.Module):
            def forward(self,x,t):
                n=len(x);m=torch.zeros(n,6);return {'median':m,'quantiles':torch.stack((m-1,m,m+1),-1),'price_hidden':torch.zeros(n,6,128),'scale_ratio':torch.ones(n),'unit_scale':torch.ones(n,6)}
        class Metadata(torch.nn.Module):
            def forward(self,p,m):return p
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'data.npz';a=Path(td)/'audit.json';ids=np.array([f'e{i}' for i in range(114)]);fit=np.arange(114)
            np.savez(p,fit_indices=fit,event_ids=ids,history=np.zeros((114,4,35),np.float32),minutes=np.tile(np.arange(35,dtype=np.float32)*5,(114,1)),metadata=np.zeros((114,15),np.float32),targets_bp=np.array([object()],dtype=object))
            a.write_text(json.dumps({'prepared_npz_sha256':'fake','validation_or_test_opened':False,'proof':{'fit_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest()}}))
            with patch('scripts.run_semantic_innovation.sha',return_value='fake'),patch('scripts.run_semantic_innovation.EVENT_SHA','fake'),patch('scripts.run_semantic_innovation.AUDIT_SHA','fake'):
                d,unit=synthetic_event_data(p,a,Price(),Metadata(),torch.device('cpu'))
            self.assertEqual(d['targets_bp'].shape,(32,6));self.assertEqual(tuple(unit.shape),(32,6))
            np.testing.assert_array_equal(d['targets_bp'][::2],np.ones((16,6)))
            np.testing.assert_array_equal(d['targets_bp'][1::2],-np.ones((16,6)))

    def test_schedule_is_locked(self):
        self.assertAlmostEqual(lr_factor(1,800),.05);self.assertEqual(lr_factor(20,800),1.);self.assertAlmostEqual(lr_factor(800,800),.01)

    def test_real_local_price_metadata_text_interface_and_exact_null(self):
        cal={'input_scale':10.,'target_scales':[1.]*6,'vol_floor':.1,'vol_reference':1.,
             'width_scales':{'global':[[2.,2.]]*6,'local':[[2.,2.]]*6}}
        price=VolatilityPriceTransformer(cal,mode='local').eval();price.requires_grad_(False)
        metadata=EventMetadataResidual().eval();metadata.requires_grad_(False);text=SemanticInnovationResidual().eval()
        prices=torch.randn(2,4,35).cumsum(dim=-1);minutes=torch.arange(-170,5,5).repeat(2,1).float()
        b={'history':prices,'minutes':minutes,'metadata':self.meta,'current':self.cur,'cmask':self.cm,
           'past':self.past,'pmask':self.pm,'cage':self.ca,'page':self.pa}
        actual=forward(price,metadata,text,b);reference=metadata(price(prices,minutes),self.meta)
        self.assertEqual(tuple(actual['median'].shape),(2,6));self.assertEqual(tuple(actual['quantiles'].shape),(2,6,3))
        torch.testing.assert_close(actual['median'],reference['median'],atol=0,rtol=0)
        torch.testing.assert_close(actual['quantiles'],reference['quantiles'],atol=0,rtol=0)
        null_check(price,metadata,text,b)

if __name__=='__main__':unittest.main()
