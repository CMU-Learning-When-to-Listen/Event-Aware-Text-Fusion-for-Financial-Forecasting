"""CPU-only checks for the full-refit scoring boundary and provenance."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from model.event_distribution_fusion import DistributionPriceTransformer, JointEarlyFusion
from scripts import score_event_distribution_full_refit as s


def write_json(path, value):
    path.write_text(json.dumps(value))


class FullRefitScoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.scaler = {'weighted_all_training': True, 'mean': [0.] * 15, 'scale': [1.] * 15}

    def tearDown(self): self.tmp.cleanup()

    def fixture(self):
        root=self.root; extra=root/'extra.npy'; extra.write_bytes(b'70-anchors')
        scales={'input':2., 'targets':[1.,2.,3.,4.,5.,6.]}
        manifest={'schema':'event-distribution-full-refit-inputs-v1', 'cohort_id':'SPX-PX6-CAL-GRID5-DEC-v1',
          'retained_windows':205201, 'scales':scales, 'event':{'scaler':self.scaler,'sha256':'a'*64},
          'native_three_fold_audit':{'fold_counts':{'fit':144244,'select':36032,'score':24855}, 'safe_union_windows':205131,
            'full_only_windows':70, 'union_is_disjoint_subset':True,'full_only_all_cross_internal_boundaries':True,
            'full_only_anchor_times_file':extra.name,'full_only_anchor_times_file_sha256':s.sha(extra)}}
        mp=root/'manifest.json';write_json(mp,manifest);mpin=s.sha(mp);arms={};foundations={}
        for mode,passes in s.FOUNDATION_PASSES.items():
            folder=root/mode;folder.mkdir(); cp=folder/'foundation.pt'
            state={'target_scales':torch.tensor(scales['targets'])}; torch.save({'model':state},cp)
            digest=s.tensor_state_digest(state)
            st={'status':'complete','mode':mode,'completed_passes':passes,'examples_seen':205201*passes,
                'updates':101*passes,'checkpoint_sha256':s.sha(cp),'final_tensor_sha256':digest}
            sp=folder/'status.json';write_json(sp,st)
            foundations[mode]={'checkpoint_path':str(cp.relative_to(root)), 'checkpoint_sha256':s.sha(cp),
                'status_path':str(sp.relative_to(root)),'status_sha256':s.sha(sp),'final_tensor_sha256':digest}
            for kind in ('Metadata','Text'):
                name=mode+'-'+kind; n=s.EVENT_PASSES[name]; ef=folder/kind;ef.mkdir()
                ecp=ef/'event.pt';ecp.write_bytes(name.encode())
                est={'status':'complete','arm':name,'final_tensor_sha256':'b'*64,'frozen_base_tensor_sha256':digest,'checkpoint_sha256':s.sha(ecp),'completed_passes':n,'updates':6*n,
                     'examples_seen':171*n,'replay_seen':6*2048*n}
                esp=ef/'status.json';write_json(esp,est)
                arms[name]={'checkpoint_path':str(ecp.relative_to(root)),'checkpoint_sha256':s.sha(ecp),
                  'status_path':str(esp.relative_to(root)),'status_sha256':s.sha(esp), 'foundation_sha256':s.sha(cp),
                  'frozen_base_tensor_sha256':digest,'final_tensor_sha256':'b'*64,'completed_passes':n,
                  'optimizer_updates':6*n,'examples_seen':171*n,'replay_seen':6*2048*n}
        freeze={'schema':'event-distribution-refit-freeze-v1','campaign_id':s.CAMPAIGN,'status':'complete',
           'source_commit':'c'*40,'source_sha256':{},'cache_manifest_sha256':mpin,'dense_manifest_sha256':mpin,
           'event_audit_sha256':mpin,'event_pack_sha256':'a'*64,'scales':scales,'dense_scales':scales,
           'metadata_scaler':self.scaler,'arms':arms,'foundations':foundations,'validation_or_test_opened':False}
        fp=root/'freeze.json';write_json(fp,freeze)
        return fp,mp,freeze

    def test_scaler_reverse_and_reapply_with_rounding(self):
        old={'weighted_all_training':True,'mean':np.arange(15).tolist(),'scale':([2.]*15)}
        new={'weighted_all_training':True,'mean':([3.]*15),'scale':([4.]*15)}
        z=np.arange(320*15,dtype=np.float32).reshape(320,15)/7
        actual=s.remap_metadata(z,old,new)
        np.testing.assert_array_equal(actual,((z.astype('float64')*2+np.arange(15)-3)/4).astype('float32'))
        self.assertEqual(actual.dtype,np.float32)
        with self.assertRaises(ValueError): s.remap_metadata(z,old,dict(new,scale=[0.]*15))

    def test_freeze_requires_two_full_foundations_and_70_window_proof(self):
        fp,mp,fr=self.fixture()
        s.checked_full_freeze(fp,s.sha(fp),mp,s.sha(mp))
        bad=json.loads(mp.read_text());bad['native_three_fold_audit']['full_only_windows']=69;write_json(mp,bad)
        fr['cache_manifest_sha256']=fr['dense_manifest_sha256']=fr['event_audit_sha256']=s.sha(mp);write_json(fp,fr)
        with self.assertRaisesRegex(ValueError,'reconciliation'):s.checked_full_freeze(fp,s.sha(fp),mp,s.sha(mp))

    def test_foundation_actual_tensor_hash_checked(self):
        fp,mp,fr=self.fixture();cp=self.root/fr['foundations']['joint']['checkpoint_path']
        torch.save({'model':{'target_scales':torch.tensor([9.,2.,3.,4.,5.,6.])}},cp)
        stp=self.root/fr['foundations']['joint']['status_path']; st=json.loads(stp.read_text());st['checkpoint_sha256']=s.sha(cp);write_json(stp,st)
        fr['foundations']['joint']['checkpoint_sha256']=s.sha(cp);fr['foundations']['joint']['status_sha256']=s.sha(stp)
        for kind in ('Metadata','Text'):fr['arms']['joint-'+kind]['foundation_sha256']=s.sha(cp)
        write_json(fp,fr)
        with self.assertRaisesRegex(ValueError,'Foundation tensors'):s.checked_full_freeze(fp,s.sha(fp),mp,s.sha(mp))

    def test_model_tensor_and_target_buffer_are_verified(self):
        targets=[1.,2.,3.,4.,5.,6.];m=JointEarlyFusion(targets,foundation=DistributionPriceTransformer(targets));cp=self.root/'model.pt'
        ident={'schema':'event-distribution-full-event-v1','arm':'joint-Text','cache_manifest_sha256':'d'*64,'code_commit':'c'*40}
        torch.save({'model':m.state_dict(),'identity':ident,'metadata_scaler':self.scaler},cp)
        digest=s.tensor_state_digest(m.state_dict()); base=s.tensor_state_digest(m.price.state_dict())
        fr={'cache_manifest_sha256':'d'*64,'source_commit':'c'*40,'metadata_scaler':self.scaler,'arms':{'joint-Text':{'checkpoint_path':'model.pt','final_tensor_sha256':digest,'frozen_base_tensor_sha256':base}}}
        s.load_checked_model(fr,self.root/'freeze.json','joint-Text',targets)
        with self.assertRaisesRegex(ValueError,'target scale'):
            s.load_checked_model(fr,self.root/'freeze.json','joint-Text',[9.,2.,3.,4.,5.,6.])

    def test_baseline_must_match_exactly(self):
        p=np.array([[1.,2.]],dtype=np.float32);q=np.array([[[0.,1.,2.],[1.,2.,3.]]],dtype=np.float32)
        s.check_same_price_path({'joint-Price':p},{'joint-Price':q},'joint-Price',p.copy(),q.copy())
        with self.assertRaisesRegex(ValueError,'differs'):
            s.check_same_price_path({'joint-Price':p},{'joint-Price':q},'joint-Price',p+1,q)

    def test_feature_outcomes_rejected(self):
        with self.assertRaisesRegex(ValueError,'outcomes'): s.validate_features({'truth':np.zeros((149,6))})

    def prediction_fixture(self, path):
        days = np.arange(np.datetime64('2020-01-01'), np.datetime64('2020-01-01') + 125).astype(str)
        instants = [day+'T14:00:00' for day in days] + [day+'T15:00:00' for day in days[:14]]
        instants += instants[:10]
        _, inverse, counts = np.unique(instants, return_inverse=True, return_counts=True)
        p = np.zeros((149, 6), np.float32); q = np.stack([p-1,p,p+1],axis=-1)
        data={'event_ids':np.array([f'e{i}' for i in range(149)]), 'release_instants':np.array(instants),
              'weights':(1/counts[inverse]).astype(np.float32)}
        for name in (*s.ARMS,*s.BASES): data[name]=p;data[name+'_quantiles']=q
        np.savez_compressed(path, **data)
        return data

    def test_existing_marker_blocks_label_access_and_output(self):
        fp,mp,fr=self.fixture();pred=self.root/'pred';pred.mkdir();self.prediction_fixture(pred/'predictions.npz')
        receipt={'schema':'event-distribution-full-refit-frozen-predictions-v1','campaign_id':s.CAMPAIGN,'status':'frozen',
          'code_commit':fr['source_commit'],'source_sha256':s.source_hashes(),'freeze_sha256':s.sha(fp),'manifest_sha256':s.sha(mp),
          'old_features_sha256':s.FEATURES_PIN,'old_audit_sha256':s.AUDIT_PIN,'old_freeze_sha256':s.OLD_FREEZE_PIN,
          'labels_sha256':s.LABELS_PIN,'development_labels_opened':False,'scales':fr['scales'],'metadata_scaler':fr['metadata_scaler'],
          'model_tensor_sha256':{k:fr['arms'][k]['final_tensor_sha256'] for k in s.ARMS},'predictions_sha256':s.sha(pred/'predictions.npz')}
        rp=pred/'frozen-predictions.json';write_json(rp,receipt);(self.root/'development-scoring-started.json').write_text('{}')
        a=SimpleNamespace(freeze=fp,freeze_sha256=s.sha(fp),manifest=mp,manifest_sha256=s.sha(mp),predictions=pred,
            predictions_receipt_sha256=s.sha(rp),labels=self.root/'not-present-labels.npz',out=self.root/'out')
        with patch.object(s.subprocess,'check_output',return_value=fr['source_commit']+'\n'):
            with self.assertRaises(FileExistsError):s.score(a)
        self.assertFalse(a.out.exists());self.assertFalse(a.labels.exists())

    def test_valid_scoring_reads_labels_only_after_exclusive_marker(self):
        fp,mp,fr=self.fixture();pred=self.root/'pred';pred.mkdir();data=self.prediction_fixture(pred/'predictions.npz')
        labels=self.root/'labels.npz';np.savez_compressed(labels,event_ids=data['event_ids'],truth=np.zeros((149,6),np.float32))
        label_pin=s.sha(labels)
        receipt={'schema':'event-distribution-full-refit-frozen-predictions-v1','campaign_id':s.CAMPAIGN,'status':'frozen',
          'code_commit':fr['source_commit'],'source_sha256':s.source_hashes(),'freeze_sha256':s.sha(fp),'manifest_sha256':s.sha(mp),
          'old_features_sha256':s.FEATURES_PIN,'old_audit_sha256':s.AUDIT_PIN,'old_freeze_sha256':s.OLD_FREEZE_PIN,
          'labels_sha256':label_pin,'development_labels_opened':False,'scales':fr['scales'],'metadata_scaler':fr['metadata_scaler'],
          'model_tensor_sha256':{k:fr['arms'][k]['final_tensor_sha256'] for k in s.ARMS},'predictions_sha256':s.sha(pred/'predictions.npz')}
        rp=pred/'frozen-predictions.json';write_json(rp,receipt)
        a=SimpleNamespace(freeze=fp,freeze_sha256=s.sha(fp),manifest=mp,manifest_sha256=s.sha(mp),predictions=pred,
            predictions_receipt_sha256=s.sha(rp),labels=labels,out=self.root/'out')
        original=s._pin
        def check_pin(path, supplied, required=None):
            if path == labels: self.assertTrue((self.root/'development-scoring-started.json').exists())
            return original(path,supplied,required)
        with patch.object(s,'LABELS_PIN',label_pin),patch.object(s,'_pin',side_effect=check_pin), \
             patch.object(s.subprocess,'check_output',return_value=fr['source_commit']+'\n'):
            s.score(a)
        result=json.loads((a.out/'metrics.json').read_text())
        self.assertEqual(result['status'],'completed_repeated_development')
        self.assertEqual(len(result['metrics']),6);self.assertEqual(len(result['paired_gain']),10)
        self.assertEqual(result['paired_gain']['joint-Text_vs_joint-Metadata']['5']['gain_bp'],0.)

    def test_modified_source_receipt_blocks_before_marker(self):
        fp,mp,fr=self.fixture();pred=self.root/'pred';pred.mkdir();(pred/'predictions.npz').write_bytes(b'prediction')
        r={'schema':'event-distribution-full-refit-frozen-predictions-v1','campaign_id':s.CAMPAIGN,'status':'frozen',
           'freeze_sha256':s.sha(fp),'manifest_sha256':s.sha(mp),'source_sha256':{'changed':'0'*64}}
        rp=pred/'frozen-predictions.json';write_json(rp,r)
        a=SimpleNamespace(freeze=fp,freeze_sha256=s.sha(fp),manifest=mp,manifest_sha256=s.sha(mp),predictions=pred,
             predictions_receipt_sha256=s.sha(rp),labels=self.root/'missing',out=self.root/'out')
        with self.assertRaisesRegex(ValueError,'receipt mismatch'):s.score(a)
        self.assertFalse((self.root/'development-scoring-started.json').exists())

if __name__=='__main__':unittest.main()
