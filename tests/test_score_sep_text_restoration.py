import hashlib,json
import numpy as np
import pytest
from scripts.score_sep_text_restoration import check_augmented,verify_val_tails,score_from_existing_truth
from scripts.run_sep_text_restoration_full import validate_freeze


def synthetic():
    ids=np.array([f'doc{i}' for i in range(312)]);patched=tuple(ids[:16])+tuple(ids[170:174]);oldbank=np.zeros((312,1024),np.float32);oldbank[:,0]=1
    old={'event_ids':ids,'weights':np.ones(312,np.float32),'history':np.zeros((312,4,35),np.float32),'doc_offsets':np.arange(313),'chunk_embeddings':oldbank}
    pieces=[];offsets=[0]
    for event in ids:
        pieces.append(oldbank[len(offsets)-1:len(offsets)]);n=1
        if event in patched:
            row=np.zeros((1,1024),np.float32);row[:,1]=1;pieces.append(row);n+=1
        offsets.append(offsets[-1]+n)
    new={k:v.copy() for k,v in old.items()};new['doc_offsets']=np.array(offsets);new['chunk_embeddings']=np.concatenate(pieces)
    return old,new,patched

def test_only_predeclared_prefix_preserving_semantic_additions():
    old,new,patched=synthetic();proof=check_augmented(old,new,patched)
    assert proof['appended_documents']==20 and proof['appended_chunks']==20
    bad={k:v.copy() for k,v in new.items()};bad['weights'][4]=.5
    with pytest.raises(ValueError,match='nonsemantic'):check_augmented(old,bad,patched)
    bad={k:v.copy() for k,v in new.items()};bad['chunk_embeddings'][0]=bad['chunk_embeddings'][1]
    with pytest.raises(ValueError,match='prefix'):check_augmented(old,bad,patched)

def test_wrong_freeze_rejected_before_any_event_audit(tmp_path):
    f=tmp_path/'freeze.json';f.write_text('{}')
    with pytest.raises(ValueError,match='freeze hash'):validate_freeze(f,'0'*64,tmp_path/'must-not-open')

def test_invalid_prediction_receipt_prevents_truth_and_marker(tmp_path,monkeypatch):
    receipt=tmp_path/'receipt.json';receipt.write_text('{}');digest=hashlib.sha256(receipt.read_bytes()).hexdigest()
    forbidden=tmp_path/'old-scored.npz';marker=tmp_path/'marker.json';out=tmp_path/'out'
    original=np.load
    def guarded(path,*args,**kwargs):
        if str(path)==str(forbidden):raise AssertionError('truth accessed before prediction freeze')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',guarded)
    with pytest.raises(ValueError,match='receipt'):score_from_existing_truth(receipt,digest,'a'*64,'b'*40,tmp_path/'pred',forbidden,tmp_path/'metrics',out,marker)
    assert not marker.exists() and not out.exists()


def test_valid_prediction_freeze_precedes_first_truth_access(tmp_path,monkeypatch):
    import scripts.score_sep_text_restoration as module
    n=142;ids=np.array([f'id-{i:03}' for i in range(n)]);inst=np.array([f'2020-01-{1+i//24:02}T{i%24:02}:00:00Z' for i in range(n)]);points=np.zeros((n,6),np.float32)
    q=np.stack((points-1,points,points+1),axis=-1);base={'event_ids':ids,'release_instants':inst,'weights':np.ones(n,np.float32)}
    for name in ('GlobalPrice','LocalPrice','Metadata','Text','GlobalInitial','LocalInitial'):base[name]=points.copy();base[name+'_quantiles']=q.copy()
    predictions=dict(base,BodyText=points.copy(),BodyText_quantiles=q.copy());pred_path=tmp_path/'pred.npz';np.savez_compressed(pred_path,**predictions)
    scored=tmp_path/'old-scored.npz';np.savez_compressed(scored,truth=np.ones((n,6)),**base)
    old_metrics=tmp_path/'old-metrics.json';old_metrics.write_text(json.dumps({'constants_train_only_bp':{'Persistence':[0]*6}}))
    monkeypatch.setattr(module,'V1_SCORED',hashlib.sha256(scored.read_bytes()).hexdigest());monkeypatch.setattr(module,'V1_METRICS',hashlib.sha256(old_metrics.read_bytes()).hexdigest())
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps({'schema':'sep-restored-frozen-predictions-v1','campaign_id':module.CAMPAIGN,'status':'complete','freeze_sha256':'a'*64,'code_commit':'b'*40,'development_labels_opened':False,'v1_prediction_sha256':module.V1_PRED,'replay_price_metadata_exact':True,'null_semantics_exact':True,'documents':142,'prediction_sha256':hashlib.sha256(pred_path.read_bytes()).hexdigest()}));digest=hashlib.sha256(receipt.read_bytes()).hexdigest();marker=tmp_path/'marker.json';out=tmp_path/'score'
    original=np.load
    def checked(path,*args,**kwargs):
        if str(path)==str(scored):assert marker.exists()
        return original(path,*args,**kwargs)
    monkeypatch.setattr(np,'load',checked)
    module.score_from_existing_truth(receipt,digest,'a'*64,'b'*40,pred_path,scored,old_metrics,out,marker)
    result=json.loads((out/'metrics.json').read_text())
    assert result['engineering_decision']['text_metadata_predictions_exactly_equal']
    assert result['paired_gain']['Text_vs_BodyText']['5']['ci95_bp']==[0.,0.]
