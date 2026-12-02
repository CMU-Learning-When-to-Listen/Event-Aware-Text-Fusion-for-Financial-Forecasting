#!/usr/bin/env python3
"""Apply frozen corrected Qwen/metadata Ridge to a pre-frozen forward text pack.

The manifest and source pack must be frozen before this program is invoked.
No fitting, labels, market data, or model downloads are performed.
"""
import argparse, hashlib, json, re, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
from scripts.encode_fed_qwen_chunks import sha, chunks, last_token_pool
from scripts.qwen_input_policy import MODEL_DEFAULT, frame_sequences, validate_tokenizer_policy
from scripts.fed_text_only_corrected_ridge import raw_categories
from scripts.run_fed_text_information import full_embeddings

ROOT=Path(__file__).resolve().parents[1]
REV='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
HEAD='45dfc8a895a0a8560ed30378e37ab1bbd005106d3f01f32dd98a93c1b7494a75'
ARM='FullText+MetadataAvailability'
IDS=('min_20260429','stmt_20260617a','min_20260617','stmt_20260729a','min_20260729','stmt_20260916a','min_20260916','stmt_20261028a')
SOURCES=('scripts/run_fed_forward_text_reference.py','scripts/encode_fed_qwen_chunks.py','scripts/qwen_input_policy.py','scripts/fed_text_only_corrected_ridge.py','scripts/run_fed_text_information.py','experiments/fed-qwen-model-default-v2/train-cache.json')

def prior_release(row, metadata):
    now=datetime.fromisoformat(row['market_et']); candidates=[]
    if now.tzinfo is None: raise ValueError('release must be timezone-aware')
    for item in metadata:
        t=datetime.fromisoformat(item['market_et'])
        if t.tzinfo is None: raise ValueError('metadata release must be timezone-aware')
        if item['event_type']==row['event_type'] and t<now: candidates.append((t,item['event_id']))
    if not candidates: raise ValueError('no earlier same-kind release')
    t,e=max(candidates); return e,(now-t).total_seconds()/86400

def design(rows, counts, full, head, arm=ARM):
    cats,cyclic=raw_categories(rows); blocks=[]
    for i in range(2):
        levels=head[arm+'_categories_'+str(i)].astype(str)
        blocks.append((cats[:,i,None]==levels[None,:]).astype(float))
    gaps=np.array([r['previous_gap_days'] for r in rows],float)
    if np.any(gaps<=0) or np.any(np.asarray(counts)<=0): raise ValueError('invalid availability')
    raw=np.column_stack((*blocks,cyclic,np.log1p(counts),np.ones(len(rows)),np.log1p(gaps),*(([full] if full is not None else []))))
    mean=head[arm+'_scaler_mean']; scale=head[arm+'_scaler_scale']
    if raw.shape!=(len(rows),1039 if full is not None else 15) or mean.shape!=(raw.shape[1],) or np.any(scale<=0) or not np.isfinite(raw).all(): raise ValueError('invalid design')
    return (raw-mean)/scale

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','text','metadata','cohort','heads','model-dir','out'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--code-commit',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if not re.fullmatch('[0-9a-f]{40}',a.code_commit) or subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=a.code_commit: raise ValueError('code commit mismatch')
    for name in SOURCES:
        if hashlib.sha256(subprocess.check_output(['git','-C',str(ROOT),'show',a.code_commit+':'+name])).hexdigest()!=sha(ROOT/name): raise ValueError('uncommitted source: '+name)
    if a.out.exists(): raise FileExistsError(a.out)
    if sha(a.manifest)!=a.manifest_sha256: raise ValueError('manifest mismatch')
    manifest=json.loads(a.manifest.read_text())
    if manifest['cohort_sha256']!=sha(a.cohort) or manifest['text_sha256']!=sha(a.text) or manifest['metadata_sha256']!=sha(a.metadata) or manifest['heads_sha256']!=HEAD or sha(a.heads)!=HEAD or manifest['model_revision']!=REV or manifest['code_commit']!=a.code_commit: raise ValueError('frozen inputs mismatch')
    rows=[json.loads(x) for x in a.text.read_text().splitlines()];metadata=json.loads(a.metadata.read_text())
    if tuple(r['event_id'] for r in rows)!=IDS or len(metadata)!=31: raise ValueError('cohort mismatch')
    for row in rows:
        if hashlib.sha256(row['model_text'].encode()).hexdigest()!=row['model_text_sha256']: raise ValueError('text hash mismatch')
        event,gap=prior_release(row,metadata)
        if event!=row['previous_event_id'] or abs(gap-row['previous_gap_days'])>1e-10: raise ValueError('prior release mismatch')
    mm=json.loads((ROOT/SOURCES[-1]).read_text()); files={f.relative_to(a.model_dir).as_posix():sha(f) for f in sorted(a.model_dir.rglob('*')) if f.is_file()}
    if mm['revision']!=REV or files!=mm['model_files_sha256'] or files!=manifest['model_files_sha256']: raise ValueError('model snapshot mismatch')
    with np.load(a.heads,allow_pickle=False) as z: head={k:z[k].copy() for k in z.files}
    if float(head[ARM+'_alpha'])!=10000: raise ValueError('alpha mismatch')
    if a.preflight: print('Frozen forward inputs verified; no encoding.');return
    import torch
    from transformers import AutoTokenizer,AutoModel
    if torch.cuda.device_count()!=1 or 'H200' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported(including_emulation=False): raise ValueError('one native BF16 H200 required')
    tok=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,padding_side='left');validate_tokenizer_policy(tok,MODEL_DEFAULT)
    model=AutoModel.from_pretrained(a.model_dir,local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval()
    if model.config.model_type!='qwen3' or model.config.hidden_size!=1024: raise ValueError('model mismatch')
    seq=[];offset=[0];counts=[];length=[]
    for row in rows:
        tokens=tok(row['model_text'],add_special_tokens=False,truncation=False)['input_ids']; parts=chunks(tokens,1024)
        seq.extend(parts);counts.extend(map(len,parts));length.append(len(tokens));offset.append(len(seq))
    framed=frame_sequences(seq,MODEL_DEFAULT,model.config.max_position_embeddings);vectors=[]
    with torch.inference_mode():
        for i in range(0,len(framed),8):
            batch=tok.pad({'input_ids':framed[i:i+8]},padding=True,return_tensors='pt');batch={k:v.cuda() for k,v in batch.items()}
            v=torch.nn.functional.normalize(last_token_pool(model(**batch,use_cache=False).last_hidden_state,batch['attention_mask']).float(),p=2,dim=1)
            if not torch.isfinite(v).all(): raise ValueError('invalid vectors')
            vectors.append(v.cpu().numpy())
    full=full_embeddings({'doc_offsets':np.array(offset),'chunk_token_counts':np.array(counts),'chunk_embeddings':np.concatenate(vectors),'doc_token_counts':np.array(length)})
    x=design(rows,np.array(length),full,head);pred=x@head[ARM+'_coef'].T+head[ARM+'_intercept']
    meta_arm='MetadataAvailability'; meta_x=design(rows,np.array(length),None,head,meta_arm); meta_pred=meta_x@head[meta_arm+'_coef'].T+head[meta_arm+'_intercept']
    if pred.shape!=(8,2) or meta_pred.shape!=(8,2) or not np.isfinite(meta_pred).all() or not np.isfinite(pred).all(): raise ValueError('invalid prediction')
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/'predictions.npz',event_ids=np.array(IDS),horizons_minutes=np.array([20,30]),predictions=pred,metadata_predictions=meta_pred)
    (a.out/'receipt.json').write_text(json.dumps({'schema':'spx-forward-text-reference-v1','status':'frozen','cohort_sha256':manifest['cohort_sha256'],'source_text_sha256':sha(a.text),'market_outcomes_opened':False,'manifest_sha256':a.manifest_sha256,'code_commit':a.code_commit,'heads_sha256':HEAD,'predictions_sha256':sha(a.out/'predictions.npz'),'model_files_sha256':files,'source_sha256':{name:sha(ROOT/name) for name in SOURCES},'model_revision':REV,'input_policy':MODEL_DEFAULT,'chunk_tokens':1024,'batch_size':8,'limitation':'Current official text bytes are not certified release-time bytes; full text plus metadata and availability, not pure text.'},indent=2,sort_keys=True)+'\n')
if __name__=='__main__': main()
