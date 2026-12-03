"""Synthetic ordering and fingerprint checks for the staged Ridge adapter."""
import json
import tempfile
import unittest
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import run_qwen_frozen_ridge as r
from types import SimpleNamespace
from unittest.mock import patch

class TestFrozenRidge(unittest.TestCase):
    def test_prepare_rejects_mismatched_content_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); pc=root/'price'; tx=root/'text'; pc.mkdir();tx.mkdir()
            dirs={key:root/key for key in ('train_raw','train_default','val_raw','val_default')}
            for v in dirs.values():v.mkdir()
            source={}; files={}; manifest=json.loads((r.ROOT/'experiments/fed-qwen-model-default-v2/train-cache.json').read_text())
            for split,n,offset in [('train',171,0),('val',149,300)]:
                ids=np.array([f'{split}_{i}' for i in range(n)])
                dt=[(pd.Timestamp('2010-01-01 14:00')+pd.Timedelta(days=i+offset)).tz_localize('America/New_York') for i in range(n)]
                source[split]=[{'event_id':i,'event_type':'fed_speech','market_et':t.isoformat(),'text_cutoff_utc':t.tz_convert('UTC').isoformat()} for i,t in zip(ids,dt)]
                (tx/(split+'.jsonl')).write_text('synthetic '+split)
                history=np.zeros((n,4,35));history[:,1,:]=1;history[:,2,:]=-1
                path=pc/(split+'.npz');np.savez_compressed(path,event_ids=ids,history=history,past_minutes=np.tile(np.arange(-170,5,5),(n,1)),anchor_times=np.array([(t.tz_localize(None)).isoformat() for t in dt]),returns=np.zeros((n,6)))
                files[path.name]=r.sha(path)
                for suffix,policy in [('raw',r.POLICIES[0]),('default',r.POLICIES[1])]:
                    directory=dirs[split+'_'+suffix];token_counts=np.ones(n,dtype=int)
                    if split=='val' and suffix=='default': token_counts[0]=2
                    np.savez_compressed(directory/(split+'.npz'),event_ids=ids,doc_offsets=np.arange(n+1),chunk_token_counts=token_counts,doc_token_counts=token_counts,chunk_embeddings=np.ones((n,1024)))
                    r.dump(directory/'aggregate.json',{'input_policy':policy,'source_jsonl_sha256':{split:r.sha(tx/(split+'.jsonl'))},'model_revision':'97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3','model_id':manifest['model_id'],'model_source_file_sha256':manifest['model_files_sha256'],'chunk_tokens':1024,'batch_size':8,'dtype':'bfloat16','pooling':'synthetic','torch':'synthetic','script_sha256':r.sha(r.ROOT/'scripts/encode_fed_qwen_chunks.py'),'input_policy_helper_sha256':r.sha(r.ROOT/'scripts/qwen_input_policy.py'),'splits':{split:{'tokens_lost':0}},'private_file_sha256':{split+'.npz':r.sha(directory/(split+'.npz'))}})
            r.dump(pc/'metrics.json',{'cohort_id':'FED-PX6TX-ALL-CAL-REL5-EMB-v1','private_file_sha256':files})
            args=SimpleNamespace(price_cache=pc,text_dir=tx,out=root/'prepared',labels=root/'labels.npz',**dirs)
            with patch.object(r,'load_rows',side_effect=lambda _p,split:source[split]):
                with self.assertRaisesRegex(ValueError,'policy metadata differs'):r.prepare(args)
            self.assertFalse(args.out.exists());self.assertFalse(args.labels.exists())

    def test_fit_freeze_score_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); prep=root/'prep'; prep.mkdir(); out=root/'fit'; labels=root/'labels.npz'; score=root/'score'
            def rows(n,start):
                return [{'event_id':f'id{i+start}', 'event_type':'fed_speech', 'market_et':(pd.Timestamp('2010-01-01',tz='America/New_York')+pd.Timedelta(days=i+start)).isoformat(), 'text_cutoff_utc':(pd.Timestamp('2010-01-01',tz='UTC')+pd.Timedelta(days=i+start)).isoformat()} for i in range(n)]
            train=rows(171,0); val=rows(149,171); folds=[{'fit':list(range(0,k)),'dev':list(range(k,k+30))} for k in (45,75,105)]
            r.dump(prep/'metadata.json',{'rows':{'train':train,'val':val},'folds':folds})
            rng=np.random.default_rng(19); d={'train_y':rng.normal(size=(171,2))}
            for split,n in [('train',171),('val',149)]:
                d[split+'_price']=rng.normal(size=(n,12));d[split+'_availability']=rng.normal(size=(n,3))
                for p in r.POLICIES:
                    for key in ('full','delta'):d[split+'_'+p+'_'+key]=np.zeros((n,1024))
            np.savez_compressed(prep/'features.npz',**d)
            np.savez_compressed(labels,event_ids=np.array([x['event_id'] for x in val]),truth=rng.normal(size=(149,2)))
            r.dump(prep/'prepared.json',{'feature_sha256':r.sha(prep/'features.npz'),'metadata_sha256':r.sha(prep/'metadata.json'),'labels_sha256':r.sha(labels),'source_sha256':r.sha(Path(r.__file__)),'dependencies_sha256':r.dependency_hashes()})
            args=SimpleNamespace(prepared=prep,out=out,reviewed_prepared_sha256=r.sha(prep/'prepared.json'))
            np.savez_compressed(prep/'forbidden.npz',truth=np.ones((1,2)))
            with self.assertRaisesRegex(ValueError,'Unexpected NPZ'):r.fit(args)
            (prep/'forbidden.npz').unlink()
            contaminated=dict(d);contaminated['val_y']=np.zeros((149,2))
            np.savez_compressed(prep/'features.npz',**contaminated)
            receipt=json.loads((prep/'prepared.json').read_text());receipt['feature_sha256']=r.sha(prep/'features.npz')
            (prep/'prepared.json').write_text(json.dumps(receipt))
            args.reviewed_prepared_sha256=r.sha(prep/'prepared.json')
            with self.assertRaisesRegex(ValueError,'Development targets'):r.fit(args)
            np.savez_compressed(prep/'features.npz',**d)
            receipt['feature_sha256']=r.sha(prep/'features.npz');(prep/'prepared.json').write_text(json.dumps(receipt))
            args.reviewed_prepared_sha256=r.sha(prep/'prepared.json')
            r.fit(args)
            frozen_hash=r.sha(out/'frozen.json')
            wrong=root/'wrong';shutil.copytree(out,wrong);wrong_labels=root/'wrong-labels.npz'
            np.savez_compressed(wrong_labels,event_ids=np.array([x['event_id'] for x in val])[::-1],truth=np.zeros((149,2)))
            wrong_receipt=json.loads((wrong/'frozen.json').read_text());wrong_receipt['labels_sha256']=r.sha(wrong_labels)
            (wrong/'frozen.json').write_text(json.dumps(wrong_receipt))
            with self.assertRaisesRegex(ValueError,'labels do not match'):
                r.score(SimpleNamespace(frozen=wrong,labels=wrong_labels,out=root/'wrong-score',reviewed_frozen_sha256=r.sha(wrong/'frozen.json')))
            self.assertTrue((wrong/'scoring-started.json').exists())
            self.assertFalse(json.loads((out/'frozen.json').read_text())['validation_labels_accessed'])
            selected=json.loads((out/'selection.json').read_text())['selected']
            self.assertEqual(len(set(selected.values())),1)
            with np.load(out/'predictions.npz') as z:
                for arm in r.ARMS[1:]:np.testing.assert_allclose(z[arm],z['PriceMetadata'],rtol=0,atol=1e-10)
            r.score(SimpleNamespace(frozen=out,labels=labels,out=score,reviewed_frozen_sha256=frozen_hash))
            with self.assertRaises(FileExistsError):r.score(SimpleNamespace(frozen=out,labels=labels,out=score,reviewed_frozen_sha256=frozen_hash))
            with self.assertRaises(FileExistsError):r.score(SimpleNamespace(frozen=out,labels=labels,out=root/'second',reviewed_frozen_sha256=frozen_hash))
            (out/'selection.json').write_text('{}')
            with self.assertRaises(ValueError):r.score(SimpleNamespace(frozen=out,labels=labels,out=root/'tampered',reviewed_frozen_sha256=frozen_hash))
            with (prep/'features.npz').open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):r.fit(SimpleNamespace(prepared=prep,out=root/'badfit',reviewed_prepared_sha256=r.sha(prep/'prepared.json')))

if __name__=='__main__':unittest.main()
