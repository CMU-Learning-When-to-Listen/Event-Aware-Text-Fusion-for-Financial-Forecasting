#!/usr/bin/env python3
"""Reconcile prior per-document evidence and omission flags; no market outcomes.

Inputs are stored text JSONL, ordered source/model audit, existing source ledgers,
and a metadata-only SEP manifest. Never infer first-publication or version proof
from a populated field. Private output omits document text and excerpts.
"""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MERGED='results/fed-spx-news-cohort-v2/merged_evidence_ledger.csv'
SOURCES=('results/fed-spx-text-evidence-v1/fomc_statement_evidence_ledger.csv','results/fed-spx-minutes-speeches-evidence-v2/minutes_speeches_evidence_ledger.csv','results/fed-spx-board-recheck-v1/board_recheck_ledger.csv','results/fed-spx-board-testimony-evidence-v1/fed_board_testimony_evidence_ledger.csv','results/fed-spx-testimony-recheck-v2/testimony_recheck_ledger.csv')
PINS={'train':'7d34c2a1f5a34ded2bc459cf1894f390048b2cb760479cd5475dc70aa7fc5760','val':'b2e52208741d3b1a4f32d55e5cd06292b275eaa92028b81b1d4aff8abd0495be'}
ORDERED_SHA='dc0fbf2d1c46588dcac13d391a217f75cead477adf1182362f60b17fd3832d65'
SEP_IDS=('min_20120620','min_20141217','min_20150617','min_20150917','min_20151216','min_20160316','min_20160615','min_20160921','min_20170315','min_20170614','min_20170920','min_20171213','min_20180321','min_20180613','min_20181219','min_20190320','min_20190619','min_20190918','min_20191211','min_20200916')
FIELDS=('release_et','text_cutoff_utc','forecast_origin_et','evidence_class','fingerprint_sha256','fingerprint_source','evidence_url','document_url','evidence_release_clock_et','evidence_timezone','pdf_internal_moddate_utc','pdf_server_written_utc','pdf_release_line','pdf_url','pdf_written_minutes_after_release','wayback_capture_utc','wayback_matches_fingerprint','wayback_pre_cutoff_captures','wayback_replay_url','house_document_timestamp_et','current_release_line','reason','note')
EVIDENCE_NOTES={'eligible_A_official_record_plus_near_time_capture':'Prior official record plus later near-time capture; inspect capture timestamp and match for this row.', 'eligible_B_official_record_only':'Prior official record; no claim here of capture before the decision.', 'eligible_archived_copy_before_cutoff':'Prior ledger reports an archive capture before its cutoff; validate original bytes and clock independently before stricter certification.', 'eligible_document_release_line_release_day_capture':'Prior ledger reports release-line and release-day capture; a same-day capture is not necessarily within five minutes.', 'eligible_document_release_line_unmodified_file':'Prior ledger reports a document release line and an unmodified-file rule; metadata is not independently reverified here.', 'eligible_official_release_record_unmodified_file':'Prior ledger reports an official release record and unmodified-file rule; metadata is not independently reverified here.'}
REVIEW={'min_20170614':'SEP omitted; embedded balance-sheet addendum independently documented as earlier published; appendix novelty not universally adjudicated', 'min_20170920':'SEP narrative omitted; earlier separate projections include table and figures, but not all narrative', 'min_20170315':'SEP narrative/figures omitted; original PDF previously inspected', 'min_20181219':'SEP narrative/figures omitted; original PDF previously inspected', 'speech_powell20181002a':'low-match examples include publication header, references and chart material; not all unmatched text individually adjudicated', 'speech_brainard20181203a':'low-match examples include figures and figure notes; not all unmatched text individually adjudicated', 'speech_brainard20210224a':'low-match examples include unemployment figures and notes; not all unmatched text individually adjudicated', 'testimony_quarles20200512a':'sampled unmatched text is an attribution/header; not a complete source-version verification'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def csv_rows(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in ('train-text','val-text','ordered-rows','prior-rows','private-out','public-out'):ap.add_argument('--'+k,required=True,type=Path)
 a=ap.parse_args()
 for name,path in (('train',a.train_text),('val',a.val_text)):
  if sha(path)!=PINS[name]:raise ValueError('text input SHA mismatch')
 if sha(a.ordered_rows)!=ORDERED_SHA:raise ValueError('ordered audit SHA mismatch')
 if sha(a.prior_rows)!='9f4c7af812be4482ecce656540e3b5683c3adde087e36c600a4a912f815eada7':raise ValueError('prior row audit SHA mismatch')
 rows=[json.loads(x) for f in (a.train_text,a.val_text) for x in f.read_text().splitlines()];rows=[r for r in rows if r['event_id'] not in ('stmt_20081029a','stmt_20140430a')]
 if len(rows)!=320 or len({r['event_id'] for r in rows})!=320:raise ValueError('population mismatch')
 ordered={x['event_id']:x for x in map(json.loads,a.ordered_rows.read_text().splitlines())}
 prior={x['event_id']:x for x in map(json.loads,a.prior_rows.read_text().splitlines())}
 ledger=csv_rows(ROOT/MERGED);by={r['event_id']:r for r in ledger}
 sources={path:{r['event_id']:r for r in csv_rows(ROOT/path)} for path in SOURCES};result=[]
 for row in rows:
  eid=row['event_id'];entry=by[eid];order=ordered[eid];prev=prior[eid]
  if entry['fingerprint_sha256']!=row['fingerprint_sha256'] or entry['event_type']!=row['event_type'] or entry['split']!=row['split'] or hashlib.sha256(row['text'].encode()).hexdigest()!=row['text_sha256'] or hashlib.sha256(row['model_text'].encode()).hexdigest()!=row['model_text_sha256']:raise ValueError('identity/hash mismatch')
  links=[]
  for path,records in sources.items():
   if eid in records:
    x=records[eid];fp=x.get('fingerprint_sha256','');links.append({'source':path,'fingerprint_match':fp==row['fingerprint_sha256'] if fp else None,'prior_eligibility':x.get('eligibility') or None})
  if not any(x['fingerprint_match'] is True for x in links):raise ValueError('no source-ledger fingerprint match '+eid)
  if any(x['fingerprint_match'] is False for x in links):raise ValueError('conflicting prior fingerprint '+eid)
  result.append({'event_id':eid,'split':row['split'],'event_type':row['event_type'],'text_sha256':row['text_sha256'],'model_text_sha256':row['model_text_sha256'],'ledger_evidence':{k:entry.get(k) or None for k in FIELDS},'source_ledger_links':links,'prior_availability_evidence_interpretation':EVIDENCE_NOTES[entry['evidence_class']],'source_equals_model':row['text']==row['model_text'],'source_aware_paragraph_boundary_known':prev['source_aware_paragraph_count'] is not None,'source_boundary_class':prev['source_boundary_class'],'omission_triage':('stored_pair_identical' if row['text']==row['model_text'] else 'known_sep_with_other_differences_possible' if eid in SEP_IDS else 'manually_reviewed_non_sep_mixed' if eid in REVIEW else 'low_match_not_manually_explained' if order['low_coverage_sentences'] else 'different_no_low_match_flag'),'heuristic_low_match_sentence_count':order['low_coverage_sentences'],'heuristic_low_match_words':order['low_coverage_words'],'ordered_sentence_matching':order['ordered_sentence_matching'],'known_sep_omission':eid in SEP_IDS,'sep_patch_status':('prepared train16 patch, source/publisher consistency scoped' if eid in SEP_IDS and row['split']=='train' else 'prepared isolated development4 patch; post-freeze use only' if eid in SEP_IDS else 'no SEP patch identified'),'manual_scope_note':REVIEW.get(eid),'independent_actual_publication_instant_verified':None,'release_time_bytes_independently_certified':None})
 if sum(r['known_sep_omission'] for r in result)!=20:raise ValueError('SEP IDs mismatch')
 a.private_out.parent.mkdir(parents=True,exist_ok=True);a.private_out.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in result));a.private_out.chmod(0o600)
 c=lambda predicate:sum(bool(predicate(r)) for r in result)
 agg={'schema':'fed-existing-evidence-reconciliation-v1','scope':'320 stored texts; prior ledger reconciliation and existing source/model omission heuristics; no financial outcomes','documents':len(result),'event_types':dict(Counter(r['event_type'] for r in result)), 'evidence_classes':dict(Counter(r['ledger_evidence']['evidence_class'] for r in result)),
 'source_fingerprint_matches':c(lambda r:any(z['fingerprint_match'] is True for z in r['source_ledger_links'])),
 'recorded_fields':{name:c(lambda r:r['ledger_evidence'][name]) for name in ('release_et','text_cutoff_utc','forecast_origin_et','evidence_release_clock_et','pdf_internal_moddate_utc','pdf_server_written_utc','pdf_release_line','wayback_capture_utc','house_document_timestamp_et')},
 'stored_source_equals_model':c(lambda r:r['source_equals_model']),'low_match_sentence_flag_documents':c(lambda r:r['heuristic_low_match_sentence_count']>0),'low_match_flags_outside_20_known_sep':c(lambda r:r['heuristic_low_match_sentence_count']>0 and not r['known_sep_omission']),'known_sep_omission_documents':c(lambda r:r['known_sep_omission']),'known_sep_split':dict(Counter(r['split'] for r in result if r['known_sep_omission'])),'manually_reviewed_scope_examples':len(REVIEW),'omission_triage':dict(Counter(r['omission_triage'] for r in result)),'source_boundary_unknown_documents':c(lambda r:not r['source_aware_paragraph_boundary_known']),
 'independent_actual_publication_instant_newly_certified':0,'release_time_original_bytes_newly_certified':0,
 'interpretation':'Prior classifications and fields are retained; no independent re-verification of every historical source. Ordered fivegram/sentence flags are heuristic; source text extraction and original source can themselves omit content. SEP figure images are not transcribed.',
 'prepared_sep_patch_sha256':{'train16':'eb7077424cc3870f87b65208719fb2e6cab815a0ffd62e259344cd4496e4ff87','isolated_development4':'2bc75c4486a97902981d90d9f49f8861f3462b21d0539533459ed4be34928609'},'source_sha256':{path:sha(ROOT/path) for path in (MERGED,*SOURCES)},'ordered_audit_sha256':ORDERED_SHA,'prior_row_audit_sha256':sha(a.prior_rows),'private_rows_sha256':sha(a.private_out),'train_text_sha256':PINS['train'],'val_text_sha256':PINS['val']}
 a.public_out.write_text(json.dumps(agg,indent=2,sort_keys=True)+'\n');print(json.dumps(agg,indent=2,sort_keys=True))
if __name__=='__main__':main()
