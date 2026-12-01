#!/usr/bin/env python3
"""Fit-only policy-edit feasibility: no model inference, embeddings, or outcomes."""
import argparse, collections, hashlib, json, re, sys
from fractions import Fraction
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
import transformers,tokenizers
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.audit_event_paragraph_interventions import (sha,load_selected_rows,PACK_SHA,TEXT_SHA,PARA_SHA)
from scripts.qwen_input_policy import validate_tokenizer_policy,MODEL_DEFAULT

MANIFEST_SHA='91da61ede403d81b93eedb3727369bfefd7373e89ff33e99bc35f891433a9874'
MAP_SHA='95776a1939797d5c4e3e144d3945dd989276eb1670588c1e667470e49513c495'
CLAUSE=re.compile(r'\b(?:decided(?: today)? to|will)\s+(raise|lower|keep|maintain)\b[^.]{0,130}\bfederal funds rate\b[^.]{0,90}',re.I)
TARGET=re.compile(r'(?:to|at)\s+(\d+(?:-\d+/\d+)?|\d+/\d+)(?:\s+to\s+(\d+(?:-\d+/\d+)?|\d+/\d+))?\s+percent',re.I)
AMOUNT=re.compile(r'\b(?:(?:by|from)\s+(?:\d|one\b|two\b|three\b|a\s+quarter\b|a\s+half\b)|\d+(?:\.\d+)?\s+(?:basis|percentage)\s+points?\b)',re.I)

def parse(v):
 if '-' in v:
  whole,part=v.split('-',1);return Fraction(whole)+Fraction(part)
 return Fraction(v)
def statement(text):
 matches=list(CLAUSE.finditer(re.sub(r'\s+',' ',text)));actions={('maintain' if m.group(1).lower() in ('keep','maintain') else m.group(1).lower()) for m in matches};n=[(m,TARGET.search(m.group())) for m in matches];n=[(m,t) for m,t in n if t]
 if len(actions)!=1 or len(n)!=1:return None
 m,t=n[0];lo,hi=t.groups();return (next(iter(actions)),parse(lo),parse(hi) if hi else parse(lo))
def direction(lo,hi,plo,phi):
 if lo==plo and hi==phi:return 'maintain'
 if lo>=plo and hi>=phi and (lo>plo or hi>phi):return 'raise'
 if lo<=plo and hi<=phi and (lo<plo or hi<phi):return 'lower'
 return 'ambiguous'
def bump(v):
 if v is None:return None
 m=re.fullmatch(r'(?:(\d+)-)?(1/4|1/2)',v)
 if not m:return None
 return (m.group(1)+'-' if m.group(1) else '')+{'1/4':'1/2','1/2':'3/4'}[m.group(2)]
def tokenize(tok,s):
 raw=tok(s,add_special_tokens=False,truncation=False)['input_ids'];framed=tok(s,add_special_tokens=True,truncation=False)['input_ids']
 if framed!=raw+[151643]:raise ValueError('framing mismatch')
 return len(raw),len(framed)
def main():
 p=argparse.ArgumentParser()
 for name in ('pack','text','paragraph-pack','map','model','model-manifest','out'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 for path,digest in ((a.pack,PACK_SHA),(a.text,TEXT_SHA),(a.paragraph_pack,PARA_SHA),(a.map,MAP_SHA),(a.model_manifest,MANIFEST_SHA)):
  if sha(path)!=digest:raise ValueError('input digest mismatch')
 manifest=json.loads(a.model_manifest.read_text())
 for name in ('tokenizer.json','tokenizer_config.json','config.json'):
  if sha(a.model/name)!=manifest['model_files_sha256'][name]:raise ValueError('tokenizer snapshot mismatch')
 tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left');validate_tokenizer_policy(tok,MODEL_DEFAULT)
 with np.load(a.pack,allow_pickle=False) as z:d={k:z[k] for k in ('fit_indices','event_ids','donor_indices')}
 with np.load(a.paragraph_pack,allow_pickle=False) as z:paragraph={k:z[k] for k in ('event_ids','doc_offsets','chunk_content_token_counts','chunk_framed_token_counts')}
 ids=d['event_ids'].astype(str);fit=set(d['fit_indices'].tolist());fitnames=set(ids[list(fit)]);docs=load_selected_rows(a.text,fitnames)
 pids=paragraph['event_ids'].astype(str);lookup={name:i for i,name in enumerate(pids)}
 rows=json.loads(a.map.read_text())['records'];assert len(rows)==60 and all(r['fit_index'] in fit for r in rows)
 checks=[]
 for r in rows:
  i=r['fit_index'];row=docs[ids[i]];paragraphs=row['model_text'].split('\n');slot=r['policy_slot'];text=paragraphs[slot]
  matches=[m for m in CLAUSE.finditer(text) if TARGET.search(m.group())]
  if len(matches)!=1:raise ValueError('mapping clause mismatch')
  m=matches[0];target=TARGET.search(text,m.start(),m.end());action=m.group(1).lower();low,high=target.groups();newlo,newhi=bump(low),bump(high)
  variants=[]
  if newlo and (high is None or newhi):
   edits=[(target.start(1),target.end(1),newlo)]
   if high is not None:edits.append((target.start(2),target.end(2),newhi))
   v=text
   for start,end,replace in reversed(edits):v=v[:start]+replace+v[end:]
   variants.append(('numeric',v,(parse(newlo),parse(newhi) if newhi else parse(newlo))))
  if action in ('raise','lower'):
   replacement={'raise':'lower','lower':'raise'}[action]
   if m.group(1)[0].isupper():replacement=replacement.capitalize()
   variants.append(('direction',text[:m.start(1)]+replacement+text[m.end(1):],(parse(low),parse(high) if high else parse(low))))
  if not variants:continue
  orig=tokenize(tok,text);pi=lookup[ids[i]];offset=int(paragraph['doc_offsets'][pi])+slot
  if (orig[0],orig[1])!=(int(paragraph['chunk_content_token_counts'][offset]),int(paragraph['chunk_framed_token_counts'][offset])):raise ValueError('original token counts differ from cache')
  donor=int(d['donor_indices'][i]);prior=None;prior_reason=None
  current_cutoff=datetime.fromisoformat(row['text_cutoff_utc']);current_market=datetime.fromisoformat(row['market_et'])
  eligible=[]
  for j in fit:
   priorrow=docs[ids[j]];past_cutoff=datetime.fromisoformat(priorrow['text_cutoff_utc']);past_market=datetime.fromisoformat(priorrow['market_et'])
   if priorrow['event_type']==row['event_type'] and past_cutoff<current_cutoff and past_market<current_market and past_market+timedelta(minutes=5)<current_cutoff:
    eligible.append((past_market,ids[j],j))
  expected=max(eligible)[2] if eligible else -1
  if donor!=expected:raise ValueError('stored donor differs from strict previous same-kind fit candidate')
  if donor<0:prior_reason='no_prior_donor'
  elif donor not in fit:prior_reason='prior_outside_fit'
  else:
   pr=docs[ids[donor]]
   if pr['event_type']!=row['event_type'] or not (datetime.fromisoformat(pr['text_cutoff_utc'])<datetime.fromisoformat(row['text_cutoff_utc']) and datetime.fromisoformat(pr['market_et'])<datetime.fromisoformat(row['market_et'])):raise ValueError('donor availability mismatch')
   prior=statement(pr['model_text'])
   if prior is None:prior_reason='prior_rate_unparsed'
  original=statement(row['model_text'])
  if original is None:raise ValueError('eligible current not parseable')
  duplicate_targets=len(list(TARGET.finditer(re.sub(r'\s+',' ',row['model_text']))))!=1
  explicit=bool(AMOUNT.search(text))
  for kind,variant,bounds in variants:
   modified=tokenize(tok,variant);reasons=[]
   if prior_reason:reasons.append(prior_reason)
   if duplicate_targets:reasons.append('multiple_target_patterns')
   if explicit:reasons.append('explicit_amount_or_from')
   if bounds[0]>bounds[1]:reasons.append('edited_bounds_reversed')
   if prior:
    current_direction=direction(original[1],original[2],prior[1],prior[2]);new_direction=direction(*bounds,prior[1],prior[2]);effective='maintain' if action in ('keep','maintain') else action
    if current_direction!=effective:reasons.append('original_action_inconsistent_with_prior')
    target_action=({'raise':'lower','lower':'raise'}[action] if kind=='direction' else effective)
    if new_direction!=target_action:reasons.append('edited_action_inconsistent_with_prior')
   checks.append({'event_id':ids[i],'candidate':kind,'donor_event_id':ids[donor] if donor>=0 and donor in fit else None,'action':action,'prior_bounds':[str(v) for v in prior[1:]] if prior else None,'original_bounds':[str(original[1]),str(original[2])],'edited_bounds':[str(v) for v in bounds],'original_content_tokens':orig[0],'original_framed_tokens':orig[1],'edited_content_tokens':modified[0],'edited_framed_tokens':modified[1],'equal_content_tokens':orig[0]==modified[0],'equal_framed_tokens':orig[1]==modified[1],'accepted_context':not reasons,'reasons':reasons})
 counts=collections.Counter(x['candidate'] for x in checks)
 if counts!={'numeric':10,'direction':8}:raise ValueError('candidate count changed')
 summary={}
 for kind in ('numeric','direction'):
  rr=[x for x in checks if x['candidate']==kind];reason=collections.Counter(y for x in rr for y in x['reasons'])
  summary[kind]={'candidates':len(rr),'equal_content_and_framed_tokens':sum(x['equal_content_tokens'] and x['equal_framed_tokens'] for x in rr),'context_gate_pass':sum(x['accepted_context'] for x in rr),'context_and_equal_token_pass':sum(x['accepted_context'] and x['equal_content_tokens'] and x['equal_framed_tokens'] for x in rr),'rejection_reasons_nonexclusive':dict(sorted(reason.items()))}
 a.out.mkdir(exist_ok=False,parents=True)
 (a.out/'private-rows.json').write_text(json.dumps(checks,indent=2,sort_keys=True)+'\n');(a.out/'private-rows.json').chmod(0o600)
 provenance={'model_manifest_sha256':MANIFEST_SHA,'model_revision':manifest['revision'],'tokenizer_file_sha256':{n:manifest['model_files_sha256'][n] for n in ('tokenizer.json','tokenizer_config.json','config.json')},'source_text_sha256':TEXT_SHA,'paragraph_cache_sha256':PARA_SHA,'event_pack_sha256':PACK_SHA,'mapping_sha256':MAP_SHA,'script_sha256':sha(Path(__file__)),'tokenizer_policy_sha256':sha(ROOT/'scripts/qwen_input_policy.py'),'transformers_version':transformers.__version__,'tokenizers_version':tokenizers.__version__,'private_rows_sha256':sha(a.out/'private-rows.json'),'scope':'114 original-training fit docs only; tokenizer only; no model encoding, predictor, returns or validation/test'}
 (a.out/'aggregates.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');(a.out/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
