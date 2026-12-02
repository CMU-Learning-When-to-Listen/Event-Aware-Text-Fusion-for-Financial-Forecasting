#!/usr/bin/env python3
"""Recalibrate metadata on all 170 paragraph-eligible original-training events.

The pinned input already contains 114 fit and 56 selection events; both become
training in the separately frozen full refit. No later development/test inputs,
embeddings, predictions, or new outcomes are opened by this preparer. Histories
and targets are inherited raw-bp training arrays, not regenerated.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.prepare_event_distribution_inputs import fit_metadata
from scripts.prepare_event_distribution_paragraph import digest_ids
from scripts.run_event_distribution_paragraph import load_events

PACK_SHA='f7fcc81875ed31bc7ce5e0b4c8711b120cd06db0b1557de789297c6a8a13e6c0'
AUDIT_SHA='285eb1c0b0a4e26eaa1f86d8df3ef7fb76dcb1a8443738415bab2b11a5c6ec14'
FIT_IDS='25a5296dbe20a436e219fc3ffa1f4eae0a1ed06bc2cf1ee9c0831135fdfa9b39'
DEV_IDS='2a54af60055af1cad7f6552671f4680f1926bd4359f37df4abff55de7e92cbce'
SOURCES=('scripts/prepare_volatility_full_events.py','scripts/prepare_event_distribution_inputs.py','scripts/prepare_event_distribution_paragraph.py','scripts/run_event_distribution_paragraph.py')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()

def refit_metadata(data,old):
 """Reverse stored float32 fit scaling, then refit using all event weights."""
 x=np.asarray(data['metadata']);w=np.asarray(data['weights'],dtype=np.float64)
 mean=np.asarray(old['mean'],dtype=np.float64);scale=np.asarray(old['scale'],dtype=np.float64)
 n=len(x)
 if x.shape!=(n,15) or w.shape!=(n,) or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('invalid event metadata/weights')
 if old.get('weighted_fit_only') is not True or mean.shape!=(15,) or scale.shape!=(15,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('invalid original metadata scaler')
 raw=x.astype(np.float64)*scale+mean
 normalized,newmean,newscale=fit_metadata(raw,np.arange(n),w)
 if not np.isfinite(normalized).all() or (newscale<=0).any():raise ValueError('invalid fitted metadata')
 return normalized,{'mean':newmean.tolist(),'scale':newscale.tolist(),'weighted_all_training':True,'n_events':n,'source':'inverse of stored float32 standardized features; rounding remains','inverse_reconstruction_bitwise_original':False}

def prepare(pack,audit_file,out):
 if sha(pack)!=PACK_SHA or sha(audit_file)!=AUDIT_SHA:raise ValueError('input hash mismatch')
 audit=json.loads(audit_file.read_text())
 if (audit['schema']!='event-distribution-paragraph-inputs-v1' or audit['documents']!=170 or audit['full_chunks']!=5359
     or audit['prepared_npz_sha256']!=PACK_SHA or audit['original_cross_shared_bar_endpoints']!=0
     or audit['validation_or_test_opened'] is not False or audit['proof']['donor_ids_unchanged'] is not True
     or audit['proof']['fit_ids_sha256']!=FIT_IDS or audit['proof']['dev_ids_sha256']!=DEV_IDS):raise ValueError('source audit contract mismatch')
 data=load_events(pack);ids=data['event_ids'].astype(str)
 if len(ids)!=170 or digest_ids(ids[data['fit_indices']])!=FIT_IDS or digest_ids(ids[data['dev_indices']])!=DEV_IDS:raise ValueError('training identity mismatch')
 normalized,scaler=refit_metadata(data,audit['original_metadata_scaler'])
 result=dict(data);result['metadata']=normalized;result['all_indices']=np.arange(170,dtype=np.int64)
 out.mkdir(parents=True,exist_ok=False);path=out/'events.npz'
 with path.open('xb') as f:np.savez_compressed(f,**result);f.flush();os.fsync(f.fileno())
 with np.load(path,allow_pickle=False) as saved:
  if set(saved.files)!=set(result):raise ValueError('saved field mismatch')
  for key,value in result.items():
   if not np.array_equal(saved[key],value):raise ValueError('saved field differs: '+key)
 receipt={'schema':'volatility-full-event-inputs-v1','status':'complete','documents':170,'full_indices_count':170,
    'event_pack_sha256':sha(path),'source_pack_sha256':PACK_SHA,'source_audit_sha256':AUDIT_SHA,
    'source_fit_ids_sha256':FIT_IDS,'source_dev_ids_sha256':DEV_IDS,'all_ids_sha256':digest_ids(ids),
    'metadata_scaler':scaler,'preparer_sha256':sha(Path(__file__)),'source_sha256':{x:sha(ROOT/x) for x in SOURCES},
    'raw_bp_history_and_targets_preserved':True,'paragraph_slots_donors_ages_preserved':True,
    'selection':'original fit/dev indices retained for provenance only; all_indices is the full refit population',
    'limitations':'Metadata inverse uses saved float32 standardized features; it does not recover exact original raw values.',
    'later_development_or_test_opened':False}
 (out/'audit.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print(json.dumps({'events':170,'event_pack_sha256':receipt['event_pack_sha256'],'audit_sha256':sha(out/'audit.json')}))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ('pack','audit','out'):p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args();prepare(a.pack,a.audit,a.out)
if __name__=='__main__':main()
