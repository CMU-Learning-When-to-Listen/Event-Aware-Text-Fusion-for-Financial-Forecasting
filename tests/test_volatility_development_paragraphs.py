import hashlib,json
import numpy as np
import pytest
from scripts.prepare_volatility_development_paragraphs import freeze_gate,build_records,make_map


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fixture_freeze(tmp_path):
    components={}
    for name in ('GlobalPrice','LocalPrice','Metadata','Text'):
        checkpoint=tmp_path/(name+'.pt');checkpoint.write_bytes(name.encode());status=tmp_path/(name+'.json')
        status.write_text(json.dumps({'status':'complete','checkpoint_sha256':digest(checkpoint)}))
        components[name]={'checkpoint_path':checkpoint.name,'checkpoint_sha256':digest(checkpoint),'status_path':status.name,'status_sha256':digest(status),'selected_tensor_sha256':'a'*64,'selected_epoch':0}
    scaler={'mean':[0]*15,'scale':[1]*15,'weighted_all_training':True}
    audit=tmp_path/'audit.json';audit.write_text(json.dumps({'schema':'volatility-full-event-inputs-v1','status':'complete','documents':170,'event_pack_sha256':'b'*64,'metadata_scaler':scaler}))
    freeze=tmp_path/'freeze.json';freeze.write_text(json.dumps({'schema':'semantic-innovation-full-freeze-v1','status':'complete','code_commit':'a'*40,'event_pack_sha256':'b'*64,'event_audit_sha256':digest(audit),'metadata_scaler':scaler,'calibration':{'input_scale':1},'components':components}))
    return freeze,audit

def test_freeze_validates_each_component_and_runs_before_text_open(tmp_path):
    f,audit=fixture_freeze(tmp_path);assert freeze_gate(f,digest(f),audit)['status']=='complete'
    (tmp_path/'Text.pt').write_bytes(b'altered')
    with pytest.raises(ValueError):make_map(f,digest(f),audit,tmp_path/'nonexistent-text',tmp_path/'out')
    assert not (tmp_path/'out').exists()

def test_exact_builder_spans_and_unknown_fallback():
    def row(e,text,source,textsource):return {'event_id':e,'model_text':text,'model_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'model_text_source':source,'text_source':textsource}
    rows=[row('a','first\nsecond','same as text','minutes statement body'),row('b','pdf\nlines','released PDF, headers removed and hyphenation joined','pdf')]
    rec=build_records(rows)
    assert rec[0]['paragraph_spans']==[[0,5],[6,12]] and rec[0]['paragraph_count']==2
    assert rec[1]['paragraph_spans'] is None
    bad=row('c','bad\n\nparagraph','same as text','minutes statement body')
    with pytest.raises(ValueError):build_records([bad])
