import hashlib,json
import numpy as np
import pytest
from scripts.encode_sep_text_patch import load_patch
from scripts.prepare_sep_text_bank import augment,array_digest

def make():
 rng=np.random.default_rng(8);n=170;ids=np.array([f'event_{i}' for i in range(n)]);bank=rng.normal(size=(n*2,1024)).astype(np.float32);off=np.arange(0,n*2+1,2,dtype=np.int64);selected=ids[:16]
 add=rng.normal(size=(16*3,1024)).astype(np.float32);add/=np.linalg.norm(add,axis=1,keepdims=True)
 old={'event_ids':ids,'doc_offsets':off,'chunk_embeddings':bank,'metadata':rng.normal(size=(n,15)).astype(np.float32),'targets_bp':rng.normal(size=(n,6)).astype(np.float32),'donor_indices':np.arange(n)-1,'all_indices':np.arange(n)}
 new={'event_ids':selected,'doc_offsets':np.arange(0,49,3,dtype=np.int64),'chunk_embeddings':add}
 return old,new,tuple(selected)

def test_preserves_original_vectors_and_non_bank_arrays():
 old,new,ids=make();result=augment(old,new,ids)
 for k in old:
  if k not in ('chunk_embeddings','doc_offsets'):assert array_digest(result[k])==array_digest(old[k])
 for i in range(170):
  x=result['chunk_embeddings'][result['doc_offsets'][i]:result['doc_offsets'][i+1]];a=old['chunk_embeddings'][old['doc_offsets'][i]:old['doc_offsets'][i+1]]
  assert np.array_equal(x[:len(a)],a)
  if i>=16:assert np.array_equal(x,a)
  else:assert np.array_equal(x[len(a):],new['chunk_embeddings'][new['doc_offsets'][i]:new['doc_offsets'][i+1]])

def test_rejects_duplicate_or_unnormalized_vectors():
 old,new,ids=make();new['event_ids'][1]=new['event_ids'][0]
 with pytest.raises(ValueError,match='ID'):augment(old,new,ids)
 old,new,ids=make();new['chunk_embeddings'][0]*=2
 with pytest.raises(ValueError,match='embeddings'):augment(old,new,ids)

def test_patch_split_and_fingerprint_gate(tmp_path,monkeypatch):
 import scripts.encode_sep_text_patch as e
 monkeypatch.setattr(e,'IDS',('one',))
 s='Federal Reserve policy statement and outlook';segment={'kind':'paragraph','text':s,'words':7,'sha256':hashlib.sha256(s.encode()).hexdigest()}
 row={'event_id':'one','schema':'fed-sep-restoration-private-v1','split':'train','append_only':True,'official_linked_sep_url':'https://www.federalreserve.gov/sep','weighted_prose_pdf_5gram_recall':.95,'segments':[segment]}
 p=tmp_path/'train.jsonl';p.write_text(json.dumps(row)+'\n');pin=hashlib.sha256(p.read_bytes()).hexdigest();assert len(load_patch(p,pin))==1
 row['split']='val';p.write_text(json.dumps(row)+'\n')
 with pytest.raises(ValueError,match='hash'):load_patch(p,pin)
 with pytest.raises(ValueError,match='identity'):load_patch(p,hashlib.sha256(p.read_bytes()).hexdigest())
