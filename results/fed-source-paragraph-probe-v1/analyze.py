#!/usr/bin/env python3
"""Verify four pinned PDF bytes and produce aggregate-only scope comparisons."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import fitz

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.audit_fed_text_versions import norm

TRAIN_SHA = '7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
SAMPLES = {
 'min_20181219': ('533e2181504e28993e5d6bf08523783126fbb98a9f2c7c5c71db45ec051b1ee9',13),
 'min_20170315': ('08c5c74847c1c9f83cdc135b9e8805d0cd56ea2878f749066e2cf47d340fcb2b',14),
 'speech_powell20181002a': ('49e1bb27e1d08cb5221d340187c0c8397c118d555363b90b93ccc4bcb2109157',18),
 'speech_brainard20181203a': ('8f0aa8716aaff541bc3a6f61c6ff3875b7d1ee0bd21f51f18c7ec702246e5ae6',18),
}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-text',type=Path,required=True);ap.add_argument('--pdf-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if sha(a.train_text)!=TRAIN_SHA:raise ValueError('train text hash mismatch')
    rows={r['event_id']:r for r in map(json.loads,a.train_text.read_text().splitlines())}
    receipt=json.loads((a.pdf_dir/'fetch-receipt.json').read_text())
    if {r['id'] for r in receipt}!=set(SAMPLES):raise ValueError('unexpected probe samples')
    items=[]
    for rr in receipt:
        name=rr['id'];expected,page=SAMPLES[name];pdf=a.pdf_dir/(name+'.pdf');r=rows[name]
        if not rr['matches'] or rr['sha256']!=expected or sha(pdf)!=expected or r['fingerprint_sha256']!=expected:
            raise ValueError('PDF byte fingerprint mismatch')
        for k in ('text','model_text'):
            if hashlib.sha256(r[k].encode()).hexdigest()!=r[k+'_sha256']:raise ValueError('stored text hash mismatch')
        doc=fitz.open(pdf);source=Counter(norm(r['text']).split());model=Counter(norm(r['model_text']).split());overlap=sum((source&model).values())
        blocks=[b for b in doc[page-1].get_text('blocks') if len(b)>6 and b[6]==0 and b[4].strip()]
        items.append({'id':name,'event_type':r['event_type'],'pdf_url':rr['url'],'pdf_sha256':expected,'pdf_pages':len(doc),
         'source_chars':len(r['text']),'model_chars':len(r['model_text']), 'source_normalized_word_occurrences':sum(source.values()),
         'model_normalized_word_occurrences':sum(model.values()),'unmatched_source_word_occurrences':sum((source-model).values()),
         'normalized_multiset_dice':2*overlap/(sum(source.values())+sum(model.values())), 'examined_page':page,'pymupdf_nonempty_text_blocks':len(blocks),
         'term_occurrences':{term:{'source':len(re.findall(re.escape(term),r['text'],re.I)), 'model':len(re.findall(re.escape(term),r['model_text'],re.I))}
                             for term in ('summary of economic projections','economic projections','figure','table','median')}})
    result={'schema':'fed-source-paragraph-probe-v1','scope':'four deliberately selected original-training examples; two minutes with large length differences and two speeches with charts/tables; not representative', 'samples':items,
     'limitations':'PDF content re-fetched from current official URLs and hash-matched to prior evidence. Matching bytes do not independently prove first publication or that appendices were newly public at decision time. Normalized word multiset differences include formatting, repetition and ordering; they are not verified missing facts or model utility. Coordinate blocks are not guaranteed paragraph boundaries.'}
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()
