"""CPU-only gates for fixed-budget full-training refit and six-model freeze."""
import json, math, tempfile, unittest, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from scripts import run_event_distribution_full_refit as r
from scripts.run_event_distribution_score import checked_freeze

class FullRefitTest(unittest.TestCase):
    def test_eval_restores_rng_and_model_mode(self):
        model=torch.nn.Dropout(.5).train();torch.manual_seed(21);state=torch.get_rng_state();expected=torch.rand(4);torch.set_rng_state(state)
        def callback():
            model.eval();torch.rand(23);return 7
        self.assertEqual(r.preserve_eval_rng(model,callback),7);self.assertTrue(model.training)
        self.assertTrue(torch.equal(torch.rand(4),expected))
    def test_event_training_evaluation_is_instant_weighted_and_uses_two_horizons(self):
        d={'history':np.zeros((3,4,35),np.float32),'targets_bp':np.tile(np.array([1,2,3],np.float32)[:,None],(1,6)),
           'weights':np.array([1.,.5,.5],np.float32)}
        model=torch.nn.Dropout(0)
        def fake(_model,_d,indices,_device,_scale,_metadata_only):
            median=torch.zeros((len(indices),6));return {'median':median,'quantiles':torch.stack((median-2,median,median+2),-1)}
        with patch.object(r,'forward_event',side_effect=fake):
            metrics=r.evaluate_event_train(model,d,torch.device('cpu'),1.,10.,True,time.monotonic()+10)
        self.assertAlmostEqual(metrics['median_mae_bp'],1.75,places=6)
        self.assertAlmostEqual(metrics['outer_pinball_bp'],.325,places=6)
        self.assertAlmostEqual(metrics['objective'],.183125,places=6)
        with self.assertRaises(TimeoutError):r.evaluate_event_train(model,d,torch.device('cpu'),1.,10.,True,0.)

    def test_fixed_passes_and_schedules(self):
        self.assertEqual(r.FOUNDATION_PASSES,{'joint':9,'detached':19})
        self.assertEqual(r.EVENT_PASSES,{'joint-Metadata':20,'joint-Text':20,'detached-Metadata':30,'detached-Text':40})
        self.assertEqual(math.ceil(205201/2048),101);self.assertEqual(math.ceil(171/32),6)
        self.assertAlmostEqual(r.lr_at(60*205201,205201),3e-6)
        self.assertAlmostEqual(r.lr_factor(1200,1200),.01)
        for n in (59,3001):
            with self.assertRaises(ValueError):r.check_budget(n)
    def test_manifest_pin_and_schema_checked_before_array_access(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'manifest.json').write_text(json.dumps({'schema':'wrong'}))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):r.validate_cache(p,'bad')
            with self.assertRaisesRegex(ValueError,'schema/contract'):r.validate_cache(p,r.sha(p/'manifest.json'))
    def test_freeze_6_completed_artifacts_and_reject_pair_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);scaler={'weighted_all_training':True,'mean':[0.]*15,'scale':[1.]*15};m={'cohort_id':'SPX-PX6-CAL-GRID5-DEC-v1','scales':{'input':1.,'targets':[1.]*6},'event':{'scaler':scaler,'sha256':'c'*64}}
            foundations={};states={};base_by_mode={}
            for mode,value in [('joint',1.),('detached',2.)]:
                folder=root/('foundation-'+mode);folder.mkdir();base={'v':torch.tensor([value])};base_sha=r.tensor_state_digest(base);base_by_mode[mode]=base_sha
                ident={'schema':'event-distribution-full-foundation-v1','cache_manifest_sha256':'a'*64,'code_commit':'b'*40,'source_sha256':{},'mode':mode,'recipe':r.FULL_PRICE_RECIPE,'validation_or_test_opened':False,'full_passes':r.FOUNDATION_PASSES[mode],'schedule_horizon_passes':60}
                cp=folder/'foundation.pt';torch.save({'identity':ident,'model':base,'completed_passes':r.FOUNDATION_PASSES[mode],'examples_seen':205201*r.FOUNDATION_PASSES[mode], 'updates':101*r.FOUNDATION_PASSES[mode],'initial_tensor_sha256':'shared-init'},cp)
                status=folder/'status.json';status.write_text(json.dumps({'status':'complete','mode':mode,'completed_passes':r.FOUNDATION_PASSES[mode],'examples_seen':205201*r.FOUNDATION_PASSES[mode],'updates':101*r.FOUNDATION_PASSES[mode],'checkpoint_sha256':r.sha(cp),'initial_tensor_sha256':'shared-init','final_tensor_sha256':base_sha}))
                foundations[mode]={'checkpoint':str(cp),'status':str(status)};states[mode]=r.sha(cp)
            dirs={}
            for key in r.ARMS:
                mode=key.split('-')[0];p=root/key;p.mkdir();dirs[key]=str(p);count=r.EVENT_PASSES[key];model={'price.v':torch.tensor([1. if mode=='joint' else 2.]),'head':torch.tensor([0.])};final=r.tensor_state_digest(model)
                ident={'schema':'event-distribution-full-event-v1','arm':key,'cache_manifest_sha256':'a'*64,'code_commit':'b'*40,'source_sha256':{},'foundation_sha256':states[mode],'validation_or_test_opened':False,'full_passes':count,'recipe':r.FULL_EVENT_RECIPE,'schedule_horizon_passes':200}
                cp=p/'refit.pt';torch.save({'identity':ident,'model':model,'metadata_scaler':scaler,'completed_passes':count,'updates':count*6,'examples_seen':count*171,'replay_seen':count*6*2048,'initial_tensor_sha256':'event-init-'+mode,'zero_start_max_delta_bp':0.,'final_tensor_sha256':final},cp)
                (p/'status.json').write_text(json.dumps({'status':'complete','arm':key,'completed_passes':count,'updates':count*6,'examples_seen':count*171,'replay_seen':count*6*2048,'checkpoint_sha256':r.sha(cp),'initial_tensor_sha256':'event-init-'+mode,'final_tensor_sha256':final,'frozen_base_tensor_sha256':base_by_mode[mode]}))
            (root/'arms.json').write_text(json.dumps(dirs));(root/'foundations.json').write_text(json.dumps(foundations))
            args=SimpleNamespace(cache=root,manifest_sha256='a'*64,inputs=root/'arms.json',foundations=root/'foundations.json',out=root/'freeze.json',code_commit='b'*40)
            with patch.object(r,'verify_commit'),patch.object(r,'hashes',return_value={}),patch.object(r,'validate_cache',return_value=(m,None,None)):
                r.freeze(args)
                f=json.loads(args.out.read_text());self.assertEqual(f['schema'],'event-distribution-refit-freeze-v1');self.assertEqual(f['campaign_id'],'event-distribution-full-refit-v1')
                self.assertEqual(f['dense_manifest_sha256'],'a'*64);self.assertEqual(set(f['foundations']),{'joint','detached'});self.assertEqual(len(f['arms']),4)
                self.assertEqual(checked_freeze(args.out,r.sha(args.out))['status'],'complete')
                with self.assertRaises(FileExistsError):r.freeze(args)
                st=Path(dirs['joint-Text'])/'status.json';data=json.loads(st.read_text());data['initial_tensor_sha256']='different'
                cp=Path(dirs['joint-Text'])/'refit.pt';payload=torch.load(cp,weights_only=False);payload['initial_tensor_sha256']='different';torch.save(payload,cp);data['checkpoint_sha256']=r.sha(cp);st.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'initialization mismatch'):r.freeze(SimpleNamespace(**{**vars(args),'out':root/'bad.json'}))
                self.assertFalse((root/'bad.json').exists())
    def test_campaign_path_cannot_escape(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.assertEqual(r.relative_inside(root/'inside',root),'inside')
            with self.assertRaises(ValueError):r.relative_inside(root.parent/'outside',root)
if __name__=='__main__':unittest.main()
