import json
import numpy as np
import pytest
from scripts import run_sep_text_restoration as r


def fixture(tmp_path):
    ids=np.array([f'id{i:03}' for i in range(170)])
    bank=np.zeros((170,1024),np.float32);bank[:,0]=1
    old={'event_ids':ids,'metadata':np.zeros((170,15)),'doc_offsets':np.arange(171),'chunk_embeddings':bank,'donor_indices':np.full(170,-1)}
    new={k:v.copy() for k,v in old.items()};new['chunk_embeddings']=np.repeat(bank,np.r_[np.full(16,2),np.ones(154,dtype=int)],axis=0);new['doc_offsets'][1:]=np.cumsum(np.r_[np.full(16,2),np.ones(154,dtype=int)])
    op=tmp_path/'old.npz';np.savez_compressed(op,**old)
    pp=tmp_path/'new.npz';np.savez_compressed(pp,**new)
    ap=tmp_path/'audit.json';a={'schema':'sep-restored-event-inputs-v1','status':'complete','scope':'train-only','original_pack_sha256':r.sha(op),'patched_pack_sha256':r.sha(pp),'later_patch_opened':False,'publisher_pdf_parity_verified':True,'patched_event_ids':[f'id{i:03}' for i in range(16)]};ap.write_text(json.dumps(a))
    return old,new,op,pp,ap,a


def test_appended_bank_keeps_all_old_rows(tmp_path):
    old,new,op,pp,ap,a=fixture(tmp_path)
    d,_=r.patched_pack(op,pp,ap,r.sha(pp),r.sha(ap),expected_ids=tuple(f'id{i:03}' for i in range(16)));assert len(d['chunk_embeddings'])==186
    new['metadata'][0,0]=1;np.savez_compressed(pp,**new);a['patched_pack_sha256']=r.sha(pp);ap.write_text(json.dumps(a))
    with pytest.raises(ValueError,match='nonsemantic'):r.patched_pack(op,pp,ap,r.sha(pp),r.sha(ap),expected_ids=tuple(f'id{i:03}' for i in range(16)))


def test_rejects_missing_later_guard_and_wrong_patch_roster(tmp_path):
    old,new,op,pp,ap,a=fixture(tmp_path)
    a['later_patch_opened']=True;ap.write_text(json.dumps(a))
    with pytest.raises(ValueError,match='audit'):r.patched_pack(op,pp,ap,r.sha(pp),r.sha(ap),expected_ids=tuple(f'id{i:03}' for i in range(16)))
    a['later_patch_opened']=False;a['patched_event_ids']=[f'id{i:03}' for i in range(1,17)];ap.write_text(json.dumps(a))
    with pytest.raises(ValueError,match='event ids'):r.patched_pack(op,pp,ap,r.sha(pp),r.sha(ap),expected_ids=tuple(f'id{i:03}' for i in range(16)))


def test_full_freeze_accepts_zero_pass_and_rejects_incomplete(tmp_path):
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    from scripts import run_sep_text_restoration_full as f
    source={'s':'d'};freeze_path=tmp_path/'v1.json';freeze_path.write_text('{}')
    native=tmp_path/'native.pt';native.write_bytes(b'native');ns=tmp_path/'native.json';ns.write_text('{}');na=tmp_path/'native-audit.json';na.write_text('{}')
    outdir=tmp_path/'refit';outdir.mkdir();model={'x':torch.zeros(1)}
    ident={'native_selection_checkpoint_sha256':r.sha(native),'event_pack_sha256':'b'*64,'event_audit_sha256':'a'*64,'v1_freeze_sha256':r.sha(freeze_path),'source_sha256':source,'code_commit':'c','later_development_or_test_opened':False}
    torch.save({'identity':ident,'epoch':0,'model':model},outdir/'final.pt')
    status={'status':'complete','checkpoint_sha256':r.sha(outdir/'final.pt'),'selected_checkpoint_reloaded':True,'completed_epoch':0,'updates':0,'initial_tensor_sha256':r.INIT,'final_tensor_sha256':r.tensor_state_digest(model)}
    (outdir/'status.json').write_text(json.dumps(status))
    a=SimpleNamespace(code_commit='c',text_output=outdir,out=tmp_path/'freeze.json',native_checkpoint_sha256=r.sha(native),native_status=ns,native_patched_audit=na,v1_freeze=freeze_path,v1_freeze_sha256=r.sha(freeze_path),patched_sha256='b'*64,patched_audit_sha256='a'*64,encoded_audit=tmp_path/'encoded.json')
    with patch.object(f,'committed',return_value=source),patch.object(f,'inputs',return_value=({},None,{},None,0,None,None)),patch.object(f,'check_encoder'):
        status['status']='failed';(outdir/'status.json').write_text(json.dumps(status))
        with pytest.raises(ValueError,match='not frozen'):f.freeze_output(a)
        assert not a.out.exists()
        status['status']='complete';(outdir/'status.json').write_text(json.dumps(status));f.freeze_output(a)
    receipt=json.loads(a.out.read_text());assert receipt['status']=='complete' and receipt['selected_passes']==0 and receipt['later_patch_opened'] is False
    with patch.object(f,'freeze_gate',return_value={}),patch.object(f,'verify_frozen_sources'):
        checked,_,_=f.validate_freeze(a.out,r.sha(a.out),tmp_path/'unused-audit');assert checked['selected_passes']==0
        (outdir/'status.json').write_text('{}')
        with pytest.raises(ValueError,match='path/hash'):f.validate_freeze(a.out,r.sha(a.out),tmp_path/'unused-audit')
