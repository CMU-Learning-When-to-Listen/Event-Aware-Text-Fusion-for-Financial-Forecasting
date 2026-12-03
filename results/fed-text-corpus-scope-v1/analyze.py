#!/usr/bin/env python3
"""Aggregate existing 320-document text/cache scope and evidence metadata.

No return, price, prediction, model inference, network or new source verification.
Private row audit contains IDs/hashes, not text. Public output contains aggregates.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.audit_fed_text_versions import norm
from scripts.encode_fed_qwen_chunks import EXCLUDE

PINS={'train_text':'7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760',
      'val_text':'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be',
      'train_qwen':'a6984387a100fcd5df0f05d94c682875e846eebdc93930216e6fcd451283abc4',
      'val_qwen':'8a55e6fe5fa726f7a902350cb26248fe97c5297460be9340ec375c0b3e47727a'}
LEDGER='results/fed-spx-news-cohort-v2/merged_evidence_ledger.csv'
RECENT='results/fed-recent-source-audit-v1/metadata.csv'
VERSIONS='results/fed-text-version-information-v1/row-metrics.json'
BUILDER='scripts/build_fed_spx_text_files.py'
STATEMENT_EXTRACTOR='scripts/verify_fomc_statement_versions.py'
PDF_EXTRACTOR='scripts/verify_minutes_speech_versions.py'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def tally(rows, key):return dict(sorted(Counter(r[key] for r in rows).items()))
def quantiles(a):return {str(k):float(v) for k,v in zip((0,25,50,75,90,99,100),np.percentile(a,[0,25,50,75,90,99,100]))}
def paragraphs(s):return [norm(p) for p in re.split(r'\n\s*\n',s) if norm(p)]


def load_source(path, split):
    lines=[json.loads(line) for line in path.read_text().splitlines()]
    expected=173 if split=='train' else 149
    if len(lines)!=expected or len({r['event_id'] for r in lines})!=expected:raise ValueError('source row count/IDs')
    if any(r['split']!=split for r in lines):raise ValueError('source split')
    for r in lines:
        for key in ('text','model_text'):
            if hashlib.sha256(r[key].encode()).hexdigest()!=r[key+'_sha256']:raise ValueError('stored text hash mismatch')
    return [r for r in lines if r['event_id'] not in EXCLUDE]


def metadata_cache(path, rows):
    with np.load(path,allow_pickle=False) as z:
        ids=z['event_ids'].astype(str); offsets=z['doc_offsets']; counts=z['doc_token_counts'];
        chunk=z['chunk_token_counts']; framed=z['chunk_model_input_token_counts']; first=z['first2048_token_counts']
        first_framed=z['first2048_model_input_token_counts']
        if len(ids)!=len(rows) or len(set(ids))!=len(ids) or set(ids)!={r['event_id'] for r in rows}:raise ValueError('cache membership')
        if (offsets.shape!=(len(ids)+1,) or offsets[0]!=0 or offsets[-1]!=len(chunk)
            or np.any(np.diff(offsets)<=0) or len(framed)!=len(chunk) or (chunk<=0).any() or (chunk>1024).any()
            or (framed<chunk).any() or len(counts)!=len(ids) or len(first)!=len(ids) or len(first_framed)!=len(ids)):
            raise ValueError('chunk schema')
        if any(int(sum(chunk[offsets[i]:offsets[i+1]]))!=int(counts[i]) for i in range(len(ids))):raise ValueError('chunk accounting')
        if not np.array_equal(first,np.minimum(counts,2048)) or (first_framed<first).any():raise ValueError('first2048 accounting')
        return {item:{'chunks':int(offsets[i+1]-offsets[i]),'content_tokens':int(counts[i]),
                      'first2048_tokens':int(first[i]),'framed_chunk_tokens':int(sum(framed[offsets[i]:offsets[i+1]])),
                      'first2048_framed_tokens':int(first_framed[i])} for i,item in enumerate(ids)}


def plot(agg, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_rows=agg['splits']['all']; n=all_rows['documents']
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    values=[all_rows['byte_equal_source_model'], n-all_rows['byte_equal_source_model'], all_rows['model_content_tokens_gt_2048'], all_rows['source_aware_line_paragraph_documents'], all_rows['pdf_line_fallback_unknown_documents']]
    bars=left.barh(['Same stored text','Different stored text','Over 2,048 content tokens','Paragraph-joined texts','PDF line fallback (unknown)'],values,color=['#4e8395','#d29558','#7c8991','#698954','#a67575'])
    left.set_xlim(0,n*1.13);left.invert_yaxis();left.set_xlabel('Documents (n=320)')
    for bar,value in zip(bars,values):left.text(value+3,bar.get_y()+bar.get_height()/2,str(value),va='center',fontsize=9)
    left.set_title('Stored text and token coverage',loc='left')
    classes=all_rows['evidence_classes']
    labels=['Official record only','Record + later capture','PDF + release record','Document PDF + release line','Release-day body capture','Before-cutoff archive']
    keys=['eligible_B_official_record_only','eligible_A_official_record_plus_near_time_capture','eligible_official_release_record_unmodified_file','eligible_document_release_line_unmodified_file','eligible_document_release_line_release_day_capture','eligible_archived_copy_before_cutoff']
    bars=right.barh(labels,[classes.get(k,0) for k in keys],color='#60899b');right.invert_yaxis();right.set_xlim(0,145);right.set_xlabel('Documents')
    for bar in bars:right.text(bar.get_width()+2,bar.get_y()+bar.get_height()/2,str(int(bar.get_width())),va='center',fontsize=9)
    right.set_title('Prior ledger classifications',loc='left')
    fig.suptitle('Stored corpus scope and evidence tiers',fontsize=13)
    fig.savefig(path,dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('train-text','val-text','train-qwen','val-qwen','private','out'):p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args()
    for key,path in [('train_text',a.train_text),('val_text',a.val_text),('train_qwen',a.train_qwen),('val_qwen',a.val_qwen)]:
        if sha(path)!=PINS[key]:raise ValueError('input hash mismatch '+key)
    train=load_source(a.train_text,'train');val=load_source(a.val_text,'val'); rows=train+val
    if len(train)!=171 or len(val)!=149 or len({r['event_id'] for r in rows})!=320:raise ValueError('320-document cohort mismatch')
    caches={**metadata_cache(a.train_qwen,train),**metadata_cache(a.val_qwen,val)}
    with (ROOT/LEDGER).open(newline='') as f:
        lr=list(csv.DictReader(f))
    ledger={r['event_id']:r for r in lr}
    if len(ledger)!=len(lr) or not all(r['event_id'] in ledger for r in rows):raise ValueError('missing/duplicate ledger membership')
    with (ROOT/RECENT).open(newline='') as f:recent=list(csv.DictReader(f))
    version=json.loads((ROOT/VERSIONS).read_text())
    recent_keys={(r['type'],r['planned_release_date']) for r in recent}
    version_keys={(r['type'],r['date']) for r in version}
    private=[]; para_all=[];source_para_all=[];sources=[];models=[]
    for row in rows:
        entry=ledger[row['event_id']]
        if (entry['fingerprint_sha256']!=row['fingerprint_sha256'] or entry['event_type']!=row['event_type']
            or entry['split']!=row['split'] or entry['evidence_class']!=row['evidence_class']
            or entry['text_cutoff_utc']!=row['text_cutoff_utc']):raise ValueError('ledger identity or fingerprint mismatch')
        source, model=row['text'],row['model_text']; source_n,model_n=norm(source),norm(model)
        a_counts,b_counts=Counter(source_n.split()),Counter(model_n.split()); overlap=sum((a_counts & b_counts).values())
        pars=paragraphs(model); para_all.extend((row['event_id'],item) for item in pars)
        source_class=row['model_text_source']
        if source_class=='web page; every paragraph found in the released PDF': boundary='normalized_web_paragraphs'
        elif source_class=='same as text' and row['text_source'].startswith(('minutes statement body','release-day archive copy')): boundary='normalized_source_paragraphs'
        elif source_class=='released PDF, headers removed and hyphenation joined': boundary='pdf_lines_unknown'
        else: boundary='unknown'
        lines=model.split('\n')
        if boundary in ('normalized_web_paragraphs','normalized_source_paragraphs') and (any(not x for x in lines) or '\r' in model or '\n'.join(lines)!=model):
            raise ValueError('invalid paragraph-joined text')
        capture=entry['wayback_capture_utc'];delta=None
        if capture:
            import pandas as pd
            capture_time=pd.to_datetime(capture,utc=True,errors='coerce')
            if not pd.isna(capture_time):delta=(capture_time-pd.to_datetime(row['text_cutoff_utc'],utc=True)).total_seconds()/60
        fp_is_model=row['fingerprint_sha256']==row['model_text_sha256']
        archive_class=entry['evidence_class'] in ('eligible_A_official_record_plus_near_time_capture','eligible_document_release_line_release_day_capture')
        capture_match=entry['wayback_matches_fingerprint'].lower()=='true' or entry['evidence_class']=='eligible_document_release_line_release_day_capture'
        near=bool(delta is not None and 0<=delta<=5 and fp_is_model and archive_class and capture_match)
        if boundary in ('normalized_web_paragraphs','normalized_source_paragraphs'):
            source_para_all.extend((row['event_id'],norm(line)) for line in lines if norm(line))
        date=row['market_et'][:10]; rkey=(row['event_type'],date)
        item={'event_id':row['event_id'],'split':row['split'],'event_type':row['event_type'],
          'text_source_class':row['text_source'].split(' (')[0], 'model_text_source_class':row['model_text_source'].split(' (')[0],
          'evidence_class':row['evidence_class'],'fingerprint_sha256':row['fingerprint_sha256'],
          'text_sha256':row['text_sha256'],'model_text_sha256':row['model_text_sha256'],
          'source_chars':len(source),'model_chars':len(model),'source_words_normalized':sum(a_counts.values()),
          'model_words_normalized':sum(b_counts.values()),'normalized_token_multiset_overlap':overlap,
          'normalized_multiset_dice':2*overlap/(sum(a_counts.values())+sum(b_counts.values())) if sum(a_counts.values())+sum(b_counts.values()) else 1.,
          'byte_equal':source==model,'normalized_equal':source_n==model_n,'model_empty':not model.strip(),
          'source_normalized_sha256':hashlib.sha256(source_n.encode()).hexdigest(),
          'model_normalized_sha256':hashlib.sha256(model_n.encode()).hexdigest(),
          'paragraphs':len(pars),'duplicate_within_doc_paragraphs':len(pars)-len(set(pars)),
          'source_boundary_class':boundary,'source_aware_paragraph_count':len(lines) if boundary in ('normalized_web_paragraphs','normalized_source_paragraphs') else None,
          'source_aware_exact_reassembly':('\n'.join(lines)==model) if boundary in ('normalized_web_paragraphs','normalized_source_paragraphs') else None,
          'recorded_cutoff_present':bool(row['text_cutoff_utc']),'ledger_release_clock_field_present':bool(entry['evidence_release_clock_et']),
          'ledger_capture_minutes_after_cutoff':delta,'ledger_capture_matching_model_normalized_fingerprint_within_5min':near,
          'independent_actual_publication_instant_verified':None,'exact_original_document_bytes_before_decision_certified':None,
          'recent_31_audit_type_date_join':rkey in recent_keys,'recent_version_type_date_join':rkey in version_keys,**caches[row['event_id']]}
        sources.append(row['text_sha256']);models.append(row['model_text_sha256']);private.append(item)
    counts=Counter(item for _,item in para_all); reused=sum(count for count in counts.values() if count>1)
    # Duplicates counted by document-membership, not just repeated lines within one document.
    bypara={}
    for event,para in para_all:bypara.setdefault(para,set()).add(event)
    cross=sum(1 for event,para in para_all if len(bypara[para])>1)
    line_docs={}
    for event,paragraph in source_para_all:line_docs.setdefault(paragraph,set()).add(event)
    shared_occurrences=sum(1 for event,paragraph in source_para_all if len(line_docs[paragraph])>1)
    def duplicates(key):
        c=Counter(r[key] for r in private);return {'duplicate_groups':sum(v>1 for v in c.values()),'documents_in_duplicate_groups':sum(v for v in c.values() if v>1)}
    def section(group):
        return {'documents':len(group),'event_types':tally(group,'event_type'),'evidence_classes':tally(group,'evidence_class'),
          'text_source_classes':tally(group,'text_source_class'),'model_text_source_classes':tally(group,'model_text_source_class'),
          'hash_verified_source_and_model':len(group),'byte_equal_source_model':sum(r['byte_equal'] for r in group),
          'normalized_equal_source_model':sum(r['normalized_equal'] for r in group),'model_empty':sum(r['model_empty'] for r in group),
          'source_chars':quantiles([r['source_chars'] for r in group]),'model_chars':quantiles([r['model_chars'] for r in group]),
          'content_tokens':quantiles([r['content_tokens'] for r in group]),'chunks':sum(r['chunks'] for r in group),
          'content_token_sum':sum(r['content_tokens'] for r in group),
          'framed_chunk_token_sum':sum(r['framed_chunk_tokens'] for r in group),
          'source_model_normalized_multiset_dice':quantiles([r['normalized_multiset_dice'] for r in group]),
          'model_content_tokens_gt_2048':sum(r['content_tokens']>2048 for r in group),
          'source_aware_line_paragraph_documents':sum(r['source_aware_paragraph_count'] is not None for r in group),
          'source_aware_line_paragraphs':sum(r['source_aware_paragraph_count'] or 0 for r in group),
          'pdf_line_fallback_unknown_documents':sum(r['source_boundary_class']=='pdf_lines_unknown' for r in group),
          'other_unknown_documents':sum(r['source_boundary_class']=='unknown' for r in group),
          'ledger_release_clock_field_present':sum(r['ledger_release_clock_field_present'] for r in group),
          'ledger_matched_fingerprint_capture_within_5min':sum(r['ledger_capture_matching_model_normalized_fingerprint_within_5min'] for r in group),
          'recent_audit_type_date_joins':sum(r['recent_31_audit_type_date_join'] for r in group),
          'recent_version_type_date_joins':sum(r['recent_version_type_date_join'] for r in group)}
    agg={'schema':'fed-text-corpus-scope-v1','status':'partial','scope':'171 train and 149 previously exposed development documents; no labels or predictions',
         'splits':{'train':section(private[:171]),'development':section(private[171:]),'all':section(private)},
         'duplicates':{'source_exact':duplicates('text_sha256'),'model_exact':duplicates('model_text_sha256'),
                       'source_normalized':duplicates('source_normalized_sha256'),'model_normalized':duplicates('model_normalized_sha256')},
         'paragraphs':{'rule':'legacy blank-line-separated model_text blocks; this is NOT the source paragraph delimiter; retained for comparison only',
                       'documents_with_only_one_block':sum(r['paragraphs']==1 for r in private),
                       'total_occurrences':len(para_all),'within_doc_duplicate_occurrences':sum(r['duplicate_within_doc_paragraphs'] for r in private),
                       'occurrences_in_repeated_blocks_anywhere':reused,'occurrences_shared_across_documents':cross,
                       'cross_document_fraction':cross/len(para_all) if para_all else None},
         'source_aware_paragraphs':{'method':'Original builder joins normalized HTML/statement/archived paragraphs with one newline; split on that newline, then join verbatim. PDF clean_text fallback newlines are line breaks and are excluded.',
            'known_documents':sum(r['source_aware_paragraph_count'] is not None for r in private),
            'known_paragraphs':sum(r['source_aware_paragraph_count'] or 0 for r in private),
            'unknown_pdf_fallback_documents':sum(r['source_boundary_class']=='pdf_lines_unknown' for r in private),
            'other_unknown_documents':sum(r['source_boundary_class']=='unknown' for r in private),
            'exact_reassembly_documents':sum(r['source_aware_exact_reassembly'] is True for r in private),
            'normalized_nonempty_paragraphs':len(source_para_all),
            'normalized_paragraph_occurrences_shared_across_documents':shared_occurrences,
            'normalized_paragraph_occurrences_shared_across_documents_fraction':shared_occurrences/len(source_para_all) if source_para_all else None,
            'correction':'Previous blank-line proxy did not recognize builder single-newline separators; this is a method correction, not a text change.',
            'builder_sha256':sha(ROOT/BUILDER),'statement_extractor_sha256':sha(ROOT/STATEMENT_EXTRACTOR),'pdf_fallback_sha256':sha(ROOT/PDF_EXTRACTOR)},
         'evidence_interpretation':{'ledger_joined_ids':len(private),'fingerprints_match':len(private),
            'scheduled_cutoff_metadata_present':sum(r['recorded_cutoff_present'] for r in private),
            'independent_actual_publication_instant_newly_certified':0,'exact_original_document_bytes_before_decision_newly_certified':0,
            'strict_certification_note':'No new independent first-publication instant or original document byte-level before-decision certification was established by this metadata audit; per-row status is not assessed rather than false. Prior ledger classes retain distinct retrospective evidence tiers, including before-cutoff archives; no raw snapshot re-verification was performed here.',
            'near_capture_note':'Count uses ledger-reported capture within five minutes and matching model-text fingerprint under prior normalized-body extraction; not full-page byte equality or exact first-publication time.',
            'recent_join_rule':'event type plus release date; 31 recent candidate evidence is a separate population, not a blanket certificate.'},
         'analyzer_sha256':sha(Path(__file__)),
         'input_sha256':dict(PINS,merged_ledger=sha(ROOT/LEDGER),recent_metadata=sha(ROOT/RECENT),recent_version_rows=sha(ROOT/VERSIONS)),
         'limitations':'The legacy blank-line block proxy is not a paragraph measure; source-aware single-newline boundaries recover builder output, but do not certify original-release structure or availability. Differences and repeated normalized blocks are descriptive, not proof of information leakage, semantic loss, usefulness, or release-time availability. Fingerprints identify different objects across evidence classes; actual historical release time and exact bytes remain incompletely certified.'}
    a.private.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=True)
    with (a.private/'rows.jsonl').open('w') as f:
        for row in private:f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    agg['private_row_audit_sha256']=sha(a.private/'rows.jsonl')
    (a.out/'aggregates.json').write_text(json.dumps(agg,indent=2,sort_keys=True,allow_nan=False)+'\n')
    plot(agg,a.out/'figure.png')
    print(json.dumps({'all':agg['splits']['all'],'duplicates':agg['duplicates'],'paragraphs':agg['paragraphs']},indent=2))


if __name__=='__main__':main()
