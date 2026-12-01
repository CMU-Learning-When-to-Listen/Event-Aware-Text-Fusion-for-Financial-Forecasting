#!/usr/bin/env python3
"""Check four retained model paragraph maps and PDF evidence, training only."""
import argparse, hashlib, json, sys
from pathlib import Path
import pypdf
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from verify_minutes_speech_versions import letters,clean_pdf_text,pdf_info

TRAIN_SHA='7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
IDS=('min_20181219','min_20170315','speech_powell20181002a','speech_brainard20181203a')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for flag in ('train-text','pdf-dir','map','out'):p.add_argument('--'+flag,required=True,type=Path)
 a=p.parse_args()
 if sha(a.train_text)!=TRAIN_SHA:raise ValueError('training text hash mismatch')
 manifest=json.loads((a.map/'manifest.json').read_text())
 if manifest['train_text_sha256']!=TRAIN_SHA or manifest['map_sha256']!=sha(a.map/'paragraph-spans.jsonl'):raise ValueError('map mismatch')
 maps={r['event_id']:r for r in map(json.loads,(a.map/'paragraph-spans.jsonl').read_text().splitlines())}
 rows={r['event_id']:r for r in map(json.loads,a.train_text.read_text().splitlines())}
 items=[]
 for name in IDS:
  r=rows[name]; m=maps[name]; pdf=a.pdf_dir/(name+'.pdf')
  if sha(pdf)!=r['fingerprint_sha256'] or m['model_text_sha256']!=r['model_text_sha256']:raise ValueError('PDF or model fingerprint mismatch')
  text=r['model_text'];parts=[text[i:j] for i,j in m['paragraph_spans']]
  if '\n'.join(parts)!=text or hashlib.sha256(text.encode()).hexdigest()!=r['model_text_sha256']:raise ValueError('paragraph reconstruction mismatch')
  stream=letters(clean_pdf_text(r['text']));count={'direct_letter_stream_matches':0,'no_direct_letter_stream_match':0,'short_less_than_8_letters':0,'greedy_in_order_direct_matches':0};cursor=0
  for part in parts:
   x=letters(part)
   if len(x)<8:count['short_less_than_8_letters']+=1;continue
   if x not in stream:count['no_direct_letter_stream_match']+=1;continue
   count['direct_letter_stream_matches']+=1;pos=stream.find(x,cursor)
   if pos>=0:count['greedy_in_order_direct_matches']+=1;cursor=pos+len(x)
  fresh=pdf_info(pdf.read_bytes())['text']
  items.append({'id':name,'pdf_sha256':sha(pdf),'model_text_sha256':r['model_text_sha256'],'paragraph_count':len(parts),
    'exact_reassembly':True,'fresh_pypdf_extraction_equals_stored_source':hashlib.sha256(fresh.encode()).hexdigest()==r['text_sha256'],**count})
 result={'schema':'fed-source-paragraph-proof-v1','train_text_sha256':TRAIN_SHA,'train_map_sha256':manifest['map_sha256'],'pypdf_version':pypdf.__version__,'samples':items,
         'limits':'Single-newline boundaries recover normalized output of original builder, not independent historical first-publication certification. Direct letter-stream check ignores digits/punctuation, allows global matching and may fail due to extraction artefacts; greedy ordered matches are a lower bound. Fresh PDF extraction byte differences have unverified causes.'}
 a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
