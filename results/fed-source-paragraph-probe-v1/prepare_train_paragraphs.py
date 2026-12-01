#!/usr/bin/env python3
"""Recover original builder's saved paragraph spans, original-training only.

Outputs private character offsets and hashes, never source/model text. PDF-cleaned
line breaks have unknown paragraph meaning and are not labeled as paragraphs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.encode_fed_qwen_chunks import EXCLUDE

TRAIN_SHA='7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760'
SOURCES=('scripts/build_fed_spx_text_files.py','scripts/verify_fomc_statement_versions.py','scripts/verify_minutes_speech_versions.py')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(text):
    """Exact Unicode character spans, with one original newline between spans."""
    lines=text.split('\n')
    if any(not line for line in lines) or '\r' in text:raise ValueError('unexpected empty paragraph/CR')
    spans=[];pos=0
    for line in lines:
        spans.append([pos,pos+len(line)]);pos+=len(line)+1
    if '\n'.join(text[a:b] for a,b in spans)!=text:raise ValueError('character reconstruction mismatch')
    return spans


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-text',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if sha(a.train_text)!=TRAIN_SHA:raise ValueError('original train text hash mismatch')
    original=[json.loads(line) for line in a.train_text.read_text().splitlines()]
    if len(original)!=173 or len({r['event_id'] for r in original})!=173:raise ValueError('input membership mismatch')
    rows=[r for r in original if r['event_id'] not in EXCLUDE]
    if len(rows)!=171:raise ValueError('expected 171 retained training documents')
    records=[]
    for r in rows:
        text=r['model_text'];actual=hashlib.sha256(text.encode()).hexdigest()
        if r['split']!='train' or actual!=r['model_text_sha256']:raise ValueError('stored model text mismatch')
        src=r['model_text_source']
        if src=='web page; every paragraph found in the released PDF':kind='normalized_web_paragraphs'
        elif src=='same as text' and r['text_source'].startswith(('minutes statement body','release-day archive copy')):kind='normalized_source_paragraphs'
        elif src=='released PDF, headers removed and hyphenation joined':kind='pdf_lines_unknown'
        else:raise ValueError('unknown source construction')
        spans=locate(text) if kind!='pdf_lines_unknown' else None
        records.append({'event_id':r['event_id'],'model_text_sha256':actual,'model_text_chars':len(text),
                        'boundary_class':kind,'paragraph_spans':spans,'paragraph_count':len(spans) if spans is not None else None,
                        'reassembly_sha256':hashlib.sha256('\n'.join(text[i:j] for i,j in spans).encode()).hexdigest() if spans is not None else None})
    counts=Counter(r['boundary_class'] for r in records)
    if counts!={'normalized_web_paragraphs':73,'normalized_source_paragraphs':97,'pdf_lines_unknown':1}:
        raise ValueError('unexpected source coverage')
    a.out.mkdir(parents=True,exist_ok=False)
    mapping=a.out/'paragraph-spans.jsonl'
    with mapping.open('x') as f:
        for r in records:f.write(json.dumps(r,sort_keys=True)+'\n')
    manifest={'schema':'fed-train-source-paragraph-spans-v1','train_text_sha256':TRAIN_SHA,'documents':171,
      'boundary_classes':dict(sorted(counts.items())),'paragraphs_recovered':sum(r['paragraph_count'] or 0 for r in records),
      'exact_reassembly_documents':sum(r['reassembly_sha256']==r['model_text_sha256'] for r in records),
      'unknown_documents':1,'offset_unit':'Python Unicode character offsets, half-open; one literal LF between spans',
      'map_sha256':sha(mapping),'preparer_sha256':sha(Path(__file__)),'builder_source_sha256':{n:sha(ROOT/n) for n in SOURCES},
      'limitations':'Recovered boundaries are normalized paragraphs output by the original builder, not a certification of original-release HTML/PDF segmentation or availability. One PDF-cleaned line-oriented document remains unknown.'}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
