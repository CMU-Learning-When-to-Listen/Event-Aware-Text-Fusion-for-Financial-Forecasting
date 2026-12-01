"""Synthetic all-training scaler, paired selection and four-arm freeze tests."""
import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from scripts import run_event_distribution_refit as r

class EventRefitTest(unittest.TestCase):
    def test_weighted_171_scaler_reconstructs_standardized_metadata(self):
        rng=np.random.default_rng(7);raw=rng.normal(size=(171,15));raw[:,4]=3.;w=rng.uniform(.5,1,size=171)
        old=StandardScaler().fit(raw[:114],sample_weight=w[:114]);stored=old.transform(raw).astype(np.float32)
        d={'metadata':stored,'weights':w};audit={'metadata_scaler':{'mean':old.mean_.tolist(),'scale':old.scale_.tolist(),'weighted_fit_only':True}}
        actual,meta=r.refit_metadata(d,audit);reconstructed=stored.astype(float)*old.scale_+old.mean_
        expected=StandardScaler().fit(reconstructed,sample_weight=w)
        np.testing.assert_allclose(meta['mean'],expected.mean_,rtol=0,atol=1e-12);np.testing.assert_allclose(meta['scale'],expected.scale_,rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual,expected.transform(reconstructed),rtol=1e-6,atol=1e-6);self.assertEqual(meta['scale'][4],1.)
        audit['metadata_scaler']['scale'][0]=0
        with self.assertRaises(ValueError):r.refit_metadata(d,audit)
    def test_full_pass_exposure_and_schedule_transfer(self):
        self.assertEqual(171//32+bool(171%32),6)
        total=r.EVENT_RECIPE['epochs']*6
        self.assertEqual(total,1200)
        self.assertEqual(r.lr_factor(20,total),1.)
        self.assertAlmostEqual(r.lr_factor(total,total),.01)
        self.assertEqual(30*6*2048,368640)

    def test_zero_pass_uses_exact_frozen_price(self):
        torch.manual_seed(9);torch.set_num_threads(1)
        base=r.DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
        model=r.JointEarlyFusion([1]*6,foundation=base);rng=np.random.default_rng(9)
        d={'history':rng.normal(size=(171,4,35)).astype(np.float32),'minutes':np.tile(np.arange(-170,5,5,dtype=np.float32),(171,1)),
           'metadata':rng.normal(size=(171,15)).astype(np.float32),'chunk_embeddings':np.zeros((171,1024),np.float32),
           'doc_offsets':np.arange(172),'donor_indices':np.full(171,-1),'current_age':np.zeros(171,np.float32),'past_age':np.zeros(171,np.float32)}
        self.assertEqual(r.exact_zero_replay(model,d,torch.device('cpu'),1.),0.)
        with torch.no_grad():model.residual_head.bias.fill_(.1)
        with self.assertRaisesRegex(ValueError,'zero-pass baseline'):r.exact_zero_replay(model,d,torch.device('cpu'),1.)

    def test_source_selection_earliest_checkpoint_and_frozen_foundation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir();torch.manual_seed(2)
            foundation=r.DistributionPriceTransformer([1]*6,d_model=8,nhead=2,dim_feedforward=16,dropout=0)
            model=r.JointEarlyFusion([1]*6,foundation=foundation);initial=model.state_dict()
            fstate={'identity':{'recipe':r.FOUNDATION_RECIPE,'auxiliary_representation':'joint','manifest_sha256':r.PIN,
                      'source_sha256':{k:r.cache.sha(r.ROOT/k) for k in ('model/event_distribution_fusion.py','model/prediction_token_transformer.py')}},
                    'epoch':60,'best_epoch':20,'best_model':foundation.state_dict()}
            fp=root/'foundation.pt';torch.save(fstate,fp);fs=root/'foundation-status.json';fs.write_text(json.dumps({'status':'complete','completed_epoch':60,'checkpoint_sha256':r.cache.sha(fp),'best_epoch':20}))
            ident={'arm':'Metadata','foundation_mode':'joint','recipe':r.EVENT_RECIPE,'dense_manifest_sha256':r.PIN,
                   'validation_or_test_opened':False,'foundation_sha256':r.cache.sha(fp),'foundation_status_sha256':r.cache.sha(fs),'source_sha256':{}}
            (run/'identity.json').write_text(json.dumps(ident));torch.save({'model':initial},run/'initial-state.pt')
            np.savez_compressed(run/'private-dev-predictions.npz',x=np.ones(1))
            curves=[{'epoch':i,'dev_mae_bp':abs(i-20) if i!=30 else 0.} for i in range(0,201,10)]
            # The minimum ties at 20/30: earliest 20 must win.
            state={'identity':ident,'epoch':200,'updates':800,'events_seen':22800,'replay_seen':800*2048,'model':initial,'best_model':initial,'curves':curves,'best_epoch':20,'best_dev_mae_bp':0.}
            torch.save(state,run/'epoch-last.pt')
            status={'status':'complete','completed_epoch':200,'best_epoch':20,'checkpoint_sha256':r.cache.sha(run/'epoch-last.pt'),
                'initial_checkpoint_sha256':r.cache.sha(run/'initial-state.pt'),'private_prediction_sha256':r.cache.sha(run/'private-dev-predictions.npz'),
                'initial_tensor_sha256':r.tensor_state_digest(initial),'frozen_base_tensor_sha256':r.tensor_state_digest(foundation.state_dict()),'selected_replay_max_delta_bp':0.}
            (run/'status.json').write_text(json.dumps(status));result=r.inspect_selection_arm('joint-Metadata',run,fp,fs)
            self.assertEqual(result['selected_passes'],20)
            state['best_epoch']=30;torch.save(state,run/'epoch-last.pt');status['best_epoch']=30;status['checkpoint_sha256']=r.cache.sha(run/'epoch-last.pt');(run/'status.json').write_text(json.dumps(status))
            with self.assertRaisesRegex(ValueError,'selected checkpoint mismatch'):r.inspect_selection_arm('joint-Metadata',run,fp,fs)

    def test_pair_selection_rejects_mismatched_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data={key:{'run_dir':'/tmp/x','foundation':'/tmp/f','foundation_status':'/tmp/s'} for key in r.ARMS};(root/'in.json').write_text(json.dumps(data))
            ident={'code_commit':'c','event_pack_sha256':'p','event_audit_sha256':'a','dense_manifest_sha256':r.PIN,'source_sha256':{},'recipe':r.EVENT_RECIPE}
            def mock(key,*args):return {'identity':dict(ident),'foundation_sha256':key.split('-')[0],'initial_tensor_sha256':'same','selected_passes':0}
            args=SimpleNamespace(inputs=root/'in.json',out=root/'selection.json')
            with patch.object(r,'inspect_selection_arm',side_effect=mock):r.select(args)
            selected=json.loads(args.out.read_text());self.assertEqual(set(selected['arms']),set(r.ARMS))
            def bad(key,*args):
                x=mock(key);x['initial_tensor_sha256']='different' if key=='joint-Text' else 'same';return x
            with patch.object(r,'inspect_selection_arm',side_effect=bad):
                with self.assertRaisesRegex(ValueError,'paired initialization'):r.select(SimpleNamespace(inputs=args.inputs,out=root/'bad.json'))
            self.assertFalse((root/'bad.json').exists())
    def test_freeze_requires_all_complete_and_detects_alteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);selection={'schema':'event-distribution-selection-v1','event_pack_sha256':'p','event_audit_sha256':'a','arms':{}}
            outputs={};scaler={'mean':[0.]*15,'scale':[1.]*15,'weighted_all_training':True};source={'code':'hash'}
            for key in r.ARMS:
                directory=root/key;directory.mkdir();outputs[key]=str(directory);init=r.tensor_state_digest({'price.v':torch.tensor([1.])});foundation='foundation-'+key.split('-')[0];base=r.tensor_state_digest({'v':torch.tensor([1.])})
                selection['arms'][key]={'selected_passes':0,'foundation_sha256':foundation,'initial_tensor_sha256':init,'frozen_base_tensor_sha256':base}
                ident={'arm':key,'source_commit':'commit','source_sha256':source,'selection_sha256':'PENDING','event_pack_sha256':'p','event_audit_sha256':'a','dense_manifest_sha256':r.PIN,'validation_inputs_opened':False,'foundation_sha256':foundation}
                outputs[key]=str(directory);(directory/'metadata-scaler.json').write_text(json.dumps(scaler))
                torch.save({'identity':ident,'model':{'price.v':torch.tensor([1.])},'metadata_scaler':scaler,'selected_passes':0,'updates':0,'examples_seen':0,'replay_seen':0,'initial_tensor_sha256':init,'frozen_base_tensor_sha256':base},directory/'refit.pt')
            selection_path=root/'selection.json';selection_path.write_text(json.dumps(selection));pin=r.cache.sha(selection_path)
            for key,directory in outputs.items():
                directory=Path(directory);payload=torch.load(directory/'refit.pt',weights_only=False);payload['identity']['selection_sha256']=pin;torch.save(payload,directory/'refit.pt')
                status={'status':'complete','arm':key,'selected_passes':0,'completed_passes':0,'updates':0,'examples_seen':0,'replay_seen':0,'checkpoint_sha256':r.cache.sha(directory/'refit.pt'),'scaler_sha256':r.cache.sha(directory/'metadata-scaler.json'),'initial_tensor_sha256':payload['initial_tensor_sha256'],'final_tensor_sha256':r.tensor_state_digest(payload['model'])}
                (directory/'status.json').write_text(json.dumps(status))
            inputs=root/'outputs.json';inputs.write_text(json.dumps(outputs));args=SimpleNamespace(selection=selection_path,selection_sha256=pin,outputs=inputs,out=root/'freeze.json');r.freeze(args)
            frozen=json.loads(args.out.read_text());self.assertEqual(frozen['status'],'complete');self.assertEqual(set(frozen['arms']),set(r.ARMS))
            self.assertTrue((root/frozen['arms']['joint-Metadata']['checkpoint_path']).exists())
            with self.assertRaises(FileExistsError):r.freeze(args)
            with (Path(outputs['joint-Text'])/'refit.pt').open('ab') as f:f.write(b'tamper')
            with self.assertRaisesRegex(ValueError,'incomplete or inconsistent'):r.freeze(SimpleNamespace(selection=selection_path,selection_sha256=pin,outputs=inputs,out=root/'bad.json'))
            self.assertFalse((root/'bad.json').exists())
if __name__=='__main__':unittest.main()
